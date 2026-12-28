//! Benchmarks (ignored by default). Run with e.g.
//!   EA_EDGES=$PWD/graph500-24-e.parquet EA_SRC=source EA_DST=target \
//!   cargo test --release --lib edge_aggregate::bench -- --ignored --nocapture
//! `EA_WORKERS` (default 12) sets the partitions, `EA_PART=k` makes only ids with
//! `id % 10 < k` participate (default: all).

use super::split_aggregates;
use crate::memory::ParquetCheckpointer;
use crate::utils::scoped_ctx;
use datafusion::error::Result;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::functions_aggregate::count::count;
use datafusion::functions_aggregate::sum::sum;
use datafusion::object_store::path::Path;
use datafusion::physical_plan::displayable;
use datafusion::prelude::*;
use std::time::Instant;

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

fn bench_ctx() -> SessionContext {
    let n: usize = env("EA_WORKERS", "12").parse().unwrap();
    let cfg = SessionConfig::new().with_target_partitions(n);
    scoped_ctx(&SessionContext::new_with_config(cfg), true)
}

fn setup_ck(label: &str) -> (ParquetCheckpointer, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("ea_bench_{label}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ck = ParquetCheckpointer::new(
        ObjectStoreUrl::local_filesystem(),
        Path::from_filesystem_path(&dir).unwrap(),
    );
    (ck, dir)
}

/// PageRank iteration-1 inputs written with `push_pre_sorted`, like `PregelBuilder::run`.
/// state: (id, delta, out_degree, participates)  edges: (src, dst)
async fn prepare(
    ctx: &SessionContext,
    ck: &mut ParquetCheckpointer,
) -> Result<(DataFrame, DataFrame)> {
    let edges = ctx
        .read_parquet(
            &env("EA_EDGES", "graph500-24-e.parquet"),
            ParquetReadOptions::default(),
        )
        .await?
        .select(vec![
            col(env("EA_SRC", "source")).alias("src"),
            col(env("EA_DST", "target")).alias("dst"),
        ])?;
    let verts = edges
        .clone()
        .select(vec![col("src").alias("id")])?
        .union(edges.clone().select(vec![col("dst").alias("id")])?)?
        .distinct()?;
    let deg = edges
        .clone()
        .aggregate(vec![col("src")], vec![count(lit(1)).alias("out_degree")])?;
    let part: i64 = env("EA_PART", "10").parse().unwrap();
    let state = verts
        .join(deg, JoinType::Left, &["id"], &["src"], None)?
        .select(vec![
            col("id"),
            lit(0.15f64).alias("delta"),
            coalesce(vec![col("out_degree"), lit(0i64)]).alias("out_degree"),
            (col("id") % lit(10i64)).lt(lit(part)).alias("participates"),
        ])?;
    let edges = ck.push_pre_sorted(ctx, "edges", edges, "src").await?;
    let state = ck.push_pre_sorted(ctx, "state", state, "id").await?;
    Ok((state, edges))
}

/// The generic plan Pregel builds for PageRank.
fn generic_messages(state: &DataFrame, edges: &DataFrame) -> Result<DataFrame> {
    state
        .clone()
        .filter(col("participates"))?
        .select(vec![
            col("id").alias("s_id"),
            col("delta").alias("s_delta"),
            col("out_degree").alias("s_out_degree"),
        ])?
        .join_on(
            edges.clone(),
            JoinType::Inner,
            vec![col("s_id").eq(col("src"))],
        )?
        .select(vec![
            col("dst").alias("id"),
            (col("s_delta") / col("s_out_degree")).alias("msg"),
        ])?
        .aggregate(vec![col("id")], vec![sum(col("msg")).alias("msg")])
}

/// The fused plan, built exactly like `FusedMessagePlan::build`.
async fn fused_messages(
    ctx: &SessionContext,
    state: &DataFrame,
    edges: &DataFrame,
) -> Result<DataFrame> {
    let src = state.clone().filter(col("participates"))?.select(vec![
        col("id"),
        (col("delta") / col("out_degree")).alias("msg"),
    ])?;
    Ok(split_aggregates(&[sum(col("msg")).alias("msg")])?
        .unwrap()
        .build(ctx, src, edges.clone())
        .await?
        .unwrap())
}

fn update(state: &DataFrame, agg: DataFrame) -> Result<DataFrame> {
    let delta = lit(0.85) * coalesce(vec![col("msg"), lit(0.0)]);
    state
        .clone()
        .join_on(
            agg.with_column_renamed("id", "am_vid")?,
            JoinType::Left,
            vec![col("id").eq(col("am_vid"))],
        )?
        .select(vec![
            col("id"),
            delta.clone().alias("delta"),
            col("out_degree"),
            delta.gt(lit(0.01)).alias("participates"),
        ])
}

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn edge_aggregate_iteration() -> Result<()> {
    let ctx = bench_ctx();
    let (mut ck, dir) = setup_ck("iteration");
    let (state, edges) = prepare(&ctx, &mut ck).await?;

    let plan = update(&state, fused_messages(&ctx, &state, &edges).await?)?
        .create_physical_plan()
        .await?;
    println!("{}", displayable(plan.as_ref()).indent(false));

    for it in 0..3 {
        // message step alone (sums materialized; `.count()` would prune the aggregate)
        let t = Instant::now();
        let n: usize = generic_messages(&state, &edges)?
            .collect()
            .await?
            .iter()
            .map(|b| b.num_rows())
            .sum();
        let tg = t.elapsed();
        let t = Instant::now();
        let m: usize = fused_messages(&ctx, &state, &edges)
            .await?
            .collect()
            .await?
            .iter()
            .map(|b| b.num_rows())
            .sum();
        let tf = t.elapsed();
        assert_eq!(n, m);
        println!("message step: generic {tg:?} | fused {tf:?} ({n} groups)");

        // full iteration as Pregel runs it
        let t = Instant::now();
        let agg = ck
            .push(
                &ctx,
                &format!("agg-{it}"),
                generic_messages(&state, &edges)?,
            )
            .await?;
        ck.push_pre_sorted(&ctx, &format!("g-{it}"), update(&state, agg)?, "id")
            .await?;
        let tg = t.elapsed();
        let t = Instant::now();
        let agg = fused_messages(&ctx, &state, &edges).await?;
        ck.push_pre_sorted(&ctx, &format!("f-{it}"), update(&state, agg)?, "id")
            .await?;
        println!("full iteration: generic {tg:?} | fused {:?}", t.elapsed());
    }
    std::fs::remove_dir_all(dir).ok();
    Ok(())
}

/// Compare two algorithm outputs (parquet dirs `EA_CMP_A`, `EA_CMP_B`) joined on `id`:
/// row counts, missing ids, exact mismatches of integer columns and the max relative
/// difference of float columns.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn compare_outputs() -> Result<()> {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::functions_aggregate::expr_fn::{max, sum as sum_fn};
    let ctx = SessionContext::new();
    let a = ctx
        .read_parquet(&env("EA_CMP_A", ""), ParquetReadOptions::default())
        .await?;
    let b = ctx
        .read_parquet(&env("EA_CMP_B", ""), ParquetReadOptions::default())
        .await?;
    let cols: Vec<(String, DataType)> = a
        .schema()
        .fields()
        .iter()
        .filter(|f| f.name() != "id")
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect();
    let rename = |df: DataFrame, p: &str| {
        let exprs: Vec<Expr> = df
            .schema()
            .fields()
            .iter()
            .map(|f| col(f.name()).alias(format!("{p}{}", f.name())))
            .collect();
        df.select(exprs)
    };
    let j = rename(a, "a_")?.join(rename(b, "b_")?, JoinType::Full, &["a_id"], &["b_id"], None)?;
    let mut aggs = vec![
        count(col("a_id")).alias("rows_a"),
        count(col("b_id")).alias("rows_b"),
        sum_fn(
            when(col("a_id").is_null().or(col("b_id").is_null()), lit(1i64))
                .otherwise(lit(0i64))?,
        )
        .alias("unmatched_ids"),
    ];
    for (c, dt) in cols {
        let (x, y) = (col(format!("a_{c}")), col(format!("b_{c}")));
        if matches!(dt, DataType::Float32 | DataType::Float64) {
            aggs.push(
                max(abs(x.clone() - y) / greatest(vec![abs(x), lit(1e-300)]))
                    .alias(format!("max_rel_diff_{c}")),
            );
        } else {
            aggs.push(
                sum_fn(
                    when(
                        Expr::BinaryExpr(datafusion::logical_expr::BinaryExpr::new(
                            Box::new(x),
                            datafusion::logical_expr::Operator::IsDistinctFrom,
                            Box::new(y),
                        )),
                        lit(1i64),
                    )
                    .otherwise(lit(0i64))?,
                )
                .alias(format!("mismatches_{c}")),
            );
        }
    }
    let res = j.aggregate(vec![], aggs)?.collect().await?;
    println!("{}", pretty_format_batches(&res)?);
    Ok(())
}
