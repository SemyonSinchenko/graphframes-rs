use super::*;
use super::{Column, Partitioning};
use datafusion::arrow::array::{Float64Array, ListArray};
use datafusion::arrow::datatypes::Float64Type;
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::functions_aggregate::array_agg::array_agg;
use datafusion::functions_aggregate::count::count;
use datafusion::functions_aggregate::expr_fn::{max, min};
use datafusion::functions_aggregate::sum::sum;
use datafusion::physical_plan::{collect, collect_partitioned, displayable};
use datafusion::prelude::{DataFrame, Expr, JoinType, SessionConfig, SessionContext, col, lit};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

fn ctx_with(partitions: usize, pool_bytes: Option<usize>) -> SessionContext {
    // small sort reservation: tests with tiny pools must not fail in the SortExec the
    // optimizer inserts below the operator for unsorted in-memory inputs
    let cfg = SessionConfig::new()
        .with_target_partitions(partitions)
        .with_batch_size(1024)
        .with_sort_spill_reservation_bytes(64 * 1024);
    let mut rt = RuntimeEnvBuilder::new();
    if let Some(b) = pool_bytes {
        rt = rt.with_memory_pool(Arc::new(FairSpillPool::new(b)));
    }
    SessionContext::new_with_config_rt(cfg, rt.build_arc().unwrap())
}

/// Random graph: `(id, w)` state and `(src, dst)` edges, deliberately unsorted.
fn random_graph(
    ctx: &SessionContext,
    vertices: i64,
    edges: usize,
    seed: u64,
) -> Result<(DataFrame, DataFrame)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ids: Vec<i64> = (0..vertices).map(|i| i * 7 - vertices).collect();
    ids.push(i64::MIN); // the table's empty-slot sentinel must work as a key
    let w: Vec<f64> = ids.iter().map(|_| rng.random_range(0.0..1.0)).collect();
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for _ in 0..edges {
        src.push(ids[rng.random_range(0..ids.len())]);
        dst.push(ids[rng.random_range(0..ids.len())]);
    }
    let state = ctx.read_batch(RecordBatch::try_from_iter(vec![
        ("id", Arc::new(Int64Array::from(ids)) as ArrayRef),
        ("w", Arc::new(Float64Array::from(w)) as ArrayRef),
    ])?)?;
    let edges = ctx.read_batch(RecordBatch::try_from_iter(vec![
        ("src", Arc::new(Int64Array::from(src)) as ArrayRef),
        ("dst", Arc::new(Int64Array::from(dst)) as ArrayRef),
    ])?)?;
    Ok((state, edges))
}

/// Reference: plain DataFusion join + aggregate.
fn reference(state: &DataFrame, edges: &DataFrame, aggs: Vec<Expr>) -> Result<DataFrame> {
    state
        .clone()
        .join(edges.clone(), JoinType::Inner, &["id"], &["src"], None)?
        .select(vec![col("dst").alias("id"), col("w")])?
        .aggregate(vec![col("id")], aggs)
}

async fn fused(
    ctx: &SessionContext,
    state: &DataFrame,
    edges: &DataFrame,
    aggs: Vec<Expr>,
) -> Result<DataFrame> {
    let lowered = split_aggregates(&aggs)?.expect("aggregates");
    Ok(lowered
        .build(ctx, state.clone(), edges.clone())
        .await?
        .expect("supported"))
}

/// Rows as `id -> debug string of the remaining columns` (order independent).
async fn rows(df: DataFrame) -> Result<BTreeMap<i64, String>> {
    let mut out = BTreeMap::new();
    for b in df.collect().await? {
        let ids = b.column(0).as_primitive::<Int64Type>();
        for r in 0..b.num_rows() {
            let rest: Vec<String> = (1..b.num_columns())
                .map(|c| {
                    let a = b.column(c);
                    if let Some(f) = a.as_any().downcast_ref::<Float64Array>() {
                        format!("{:.9}", f.value(r))
                    } else if let Some(l) = a.as_any().downcast_ref::<ListArray>() {
                        // array_agg order is not deterministic: compare as multisets
                        let v = l.value(r);
                        let mut v: Vec<String> = (0..v.len())
                            .map(|i| format!("{:.9}", v.as_primitive::<Float64Type>().value(i)))
                            .collect();
                        v.sort();
                        v.join(",")
                    } else {
                        datafusion::arrow::util::display::array_value_to_string(a, r).unwrap()
                    }
                })
                .collect();
            assert!(
                out.insert(ids.value(r), rest.join("|")).is_none(),
                "duplicate key"
            );
        }
    }
    Ok(out)
}

fn all_aggs() -> Vec<Expr> {
    vec![
        sum(col("w")).alias("s"),
        count(col("w")).alias("c"),
        min(col("w")).alias("mn"),
        max(col("w")).alias("mx"),
        array_agg(col("w")).alias("l"),
        // nested: aggregate inside a scalar expression
        (sum(col("w")) * lit(2.0) + lit(1.0)).alias("nested"),
    ]
}

fn find_ea(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.name() == "EdgeAggregateExec" {
        return Some(Arc::clone(plan));
    }
    plan.children().into_iter().find_map(find_ea)
}

#[tokio::test(flavor = "multi_thread")]
async fn matches_reference_on_unsorted_inputs() -> Result<()> {
    // in-memory, unsorted, not co-partitioned inputs: the optimizer must add
    // repartitioning and sorting below the operator
    let ctx = ctx_with(4, None);
    let (state, edges) = random_graph(&ctx, 3_000, 40_000, 1)?;
    let df = fused(&ctx, &state, &edges, all_aggs()).await?;
    let plan = df.clone().create_physical_plan().await?;
    let txt = displayable(plan.as_ref()).indent(false).to_string();
    assert!(txt.contains("EdgeAggregateExec"), "{txt}");
    assert!(
        txt.contains("RepartitionExec") && txt.contains("SortExec"),
        "{txt}"
    );

    let expected = rows(reference(&state, &edges, all_aggs())?).await?;
    assert!(expected.contains_key(&i64::MIN) || expected.len() > 1000);
    assert_eq!(rows(df).await?, expected);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn spills_under_memory_pressure() -> Result<()> {
    let ctx = ctx_with(2, Some(6 * 1024 * 1024));
    let (state, edges) = random_graph(&ctx, 60_000, 300_000, 2)?;
    let aggs = vec![
        sum(col("w")).alias("s"),
        count(col("w")).alias("c"),
        array_agg(col("w")).alias("l"),
    ];
    let df = fused(&ctx, &state, &edges, aggs.clone()).await?;
    let plan = df.clone().create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    let ea = find_ea(&plan).expect("EdgeAggregateExec in plan");
    let spills = ea.metrics().unwrap().spill_count().unwrap_or(0);
    assert!(spills > 0, "expected spilling with a 6 MiB pool");

    let got = rows(ctx.read_batches(batches)?).await?;
    // reference without memory limit
    let free = ctx_with(2, None);
    let (state, edges) = random_graph(&free, 60_000, 300_000, 2)?;
    assert_eq!(got, rows(reference(&state, &edges, aggs)?).await?);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn output_partitioning_matches_repartition_exec() -> Result<()> {
    let n = 5;
    let ctx = ctx_with(n, None);
    let (state, edges) = random_graph(&ctx, 2_000, 20_000, 3)?;
    let df = fused(&ctx, &state, &edges, vec![sum(col("w")).alias("s")]).await?;
    let plan = df.create_physical_plan().await?;
    assert!(
        matches!(plan.output_partitioning(), Partitioning::Hash(_, k) if *k == n),
        "{:?}\n{}",
        plan.output_partitioning(),
        displayable(plan.as_ref()).indent(false)
    );

    // route every key through a real RepartitionExec and compare
    let mut ours = BTreeMap::new();
    for (p, part) in collect_partitioned(Arc::clone(&plan), ctx.task_ctx())
        .await?
        .into_iter()
        .enumerate()
    {
        let mut last = None;
        for b in part {
            for &k in b.column(0).as_primitive::<Int64Type>().values() {
                assert!(last < Some(k), "partition {p} not strictly sorted");
                last = Some(k);
                ours.insert(k, p);
            }
        }
    }
    let keys = ctx.read_batch(RecordBatch::try_from_iter(vec![(
        "id",
        Arc::new(Int64Array::from(ours.keys().copied().collect::<Vec<_>>())) as ArrayRef,
    )])?)?;
    let src = keys.create_physical_plan().await?;
    let schema = src.schema();
    let rep = Arc::new(
        datafusion::physical_plan::repartition::RepartitionExec::try_new(
            src,
            Partitioning::Hash(vec![Arc::new(Column::new_with_schema("id", &schema)?)], n),
        )?,
    );
    for (p, part) in collect_partitioned(rep, ctx.task_ctx())
        .await?
        .into_iter()
        .enumerate()
    {
        for b in part {
            for k in b.column(0).as_primitive::<Int64Type>().values() {
                assert_eq!(ours[k], p, "key {k} routed differently");
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn sequential_partition_polling_does_not_deadlock() -> Result<()> {
    // enough data to fill every bounded channel many times over
    let ctx = ctx_with(4, None);
    let (state, edges) = random_graph(&ctx, 50_000, 400_000, 4)?;
    let df = fused(&ctx, &state, &edges, vec![sum(col("w")).alias("s")]).await?;
    let plan = df.create_physical_plan().await?;
    let mut total = 0;
    let run = async {
        for p in 0..plan.output_partitioning().partition_count() {
            let mut s = plan.execute(p, ctx.task_ctx())?;
            while let Some(b) = s.next().await {
                total += b?.num_rows();
            }
        }
        Ok::<_, DataFusionError>(())
    };
    tokio::time::timeout(std::time::Duration::from_secs(60), run)
        .await
        .expect("deadlock")?;
    let expected = reference(&state, &edges, vec![sum(col("w")).alias("s")])?
        .count()
        .await?;
    assert_eq!(total, expected);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn drops_null_dst_and_handles_empty_inputs() -> Result<()> {
    let ctx = ctx_with(3, None);
    let state = ctx.read_batch(RecordBatch::try_from_iter(vec![
        ("id", Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef),
        (
            "w",
            Arc::new(Float64Array::from(vec![1.0, 2.0, 4.0])) as ArrayRef,
        ),
    ])?)?;
    let edges = ctx.read_batch(RecordBatch::try_from_iter(vec![
        (
            "src",
            Arc::new(Int64Array::from(vec![1, 1, 2, 3, 9])) as ArrayRef,
        ),
        (
            "dst",
            Arc::new(Int64Array::from(vec![
                Some(2),
                None,
                Some(3),
                Some(3),
                Some(1),
            ])) as ArrayRef,
        ),
    ])?)?;
    let got = rows(fused(&ctx, &state, &edges, vec![sum(col("w")).alias("s")]).await?).await?;
    let expected: BTreeMap<i64, String> = [
        (2, "1.000000000".to_string()),
        (3, "6.000000000".to_string()),
    ]
    .into();
    assert_eq!(got, expected);

    let empty = state.clone().filter(lit(false))?;
    let got = rows(fused(&ctx, &empty, &edges, vec![sum(col("w")).alias("s")]).await?).await?;
    assert!(got.is_empty());
    Ok(())
}

#[test]
fn split_aggregates_rewrites_nested_expressions() -> Result<()> {
    let l = split_aggregates(&[
        (sum(col("m")) + lit(1)).alias("a"),
        count(col("m")).alias("b"),
    ])?
    .expect("aggregates");
    assert_eq!(l.aggregates.len(), 2);
    assert_eq!(l.post.len(), 2);
    assert!(split_aggregates(&[lit(1).alias("x")])?.is_none());
    Ok(())
}

#[test]
fn dense_key_table_interns_and_grows() {
    let mut t = DenseKeyTable::with_capacity(0);
    let mut g = Vec::new();
    let keys: Vec<i64> = (0..10_000)
        .map(|i| (i * 7919) % 5_003 - 2_500)
        .chain([i64::MIN])
        .collect();
    t.intern(&keys, &mut g);
    let distinct = t.len();
    assert_eq!(distinct, 5_004);
    let mut g2 = Vec::new();
    t.intern(&keys, &mut g2);
    assert_eq!(g, g2, "stable group ids");
    assert_eq!(t.len(), distinct);
    let keys_out = t.take_keys();
    for (k, gi) in keys.iter().zip(&g) {
        assert_eq!(keys_out[*gi], *k);
    }
    t.clear();
    assert_eq!(t.len(), 0);
    t.intern(&keys, &mut g2);
    assert_eq!(t.len(), distinct, "usable after clear");
    t.reset();
    assert_eq!(t.len(), 0);
}
