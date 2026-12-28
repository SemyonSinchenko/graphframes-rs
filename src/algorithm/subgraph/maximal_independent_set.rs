//! Maximal Independent Set
//!
//! Implementation inspired by the Apache Spark Graph Scala code distributed
//! under Apache License 2.0, ported to this project's out-of-core style.
//!
//! Algorithm: the random-priority variant of Luby, "A simple parallel
//! algorithm for the maximal independent set problem", SIAM Journal on
//! Computing, 1986.
//!
//! In every round each remaining vertex gets a fresh pseudo-random priority
//! and joins the set if its priority is lower than the priorities of all its
//! remaining neighbours (or it has no remaining neighbour). The new members and
//! their neighbours are then removed, together with all edges touching them.
//! Once no edge is left, the remaining vertices are pairwise non-adjacent and
//! all join the set. The remaining vertex with the lowest priority joins in
//! every round, so the algorithm always terminates; the expected number of
//! rounds is `O(log n)`.
//!
//! Priorities are not drawn with `random()`: they are a seeded bijective
//! 64-bit hash of the vertex id (see [`crate::expressions`]'s `mix64`). So
//! within a round two vertices never share a priority, the result is
//! deterministic for a given seed, and a re-evaluated plan always sees the
//! same priorities. Correctness does not depend on the quality of the hash,
//! only the number of rounds does.

use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::error::Result;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::functions_aggregate::expr_fn::min;
use datafusion::prelude::*;
use datafusion::{object_store::path::Path, prelude::SessionContext};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use uuid::Uuid;

use crate::expressions::mix64_expr;
use crate::memory::ParquetCheckpointer;
use crate::utils::symmetrize;
use crate::{EDGE_DST, EDGE_SRC, VERTEX_ID};
use crate::{
    GraphFrame,
    memory::CheckpointConfig,
    utils::{GraphFramesConfig, scoped_ctx},
};

/// Internal vertex-id column carried by the per-vertex MIS frames.
///
/// Deliberately distinct from [`VERTEX_ID`], [`EDGE_SRC`] and [`EDGE_DST`]
/// so joins against the edges never collide on a column name.
const MIS_V: &str = "__mis_v";
/// Priority of a remaining vertex in the current round.
const MIS_KEY: &str = "__mis_key";
/// Lowest priority among the remaining neighbours of a vertex.
const MIS_NBR_KEY: &str = "__mis_nbr_key";
/// Throw-away renamed key used only to disambiguate the two sides of a join.
const MIS_RIGHT_V: &str = "__mis_right_v";

#[derive(Debug, Clone)]
pub struct MISBuilder<'a> {
    graph: &'a GraphFrame,
    /// Storage options
    checkpoint_config: CheckpointConfig,
    /// Seed of the per-round priorities.
    random_seed: u64,
}

impl<'a> MISBuilder<'a> {
    pub fn new(graph: &'a GraphFrame) -> Self {
        MISBuilder {
            graph,
            checkpoint_config: CheckpointConfig::default_local_fs(),
            random_seed: 42,
        }
    }

    /// Set the object store URL
    pub fn with_checkpoint_store(mut self, store_url: ObjectStoreUrl) -> Self {
        self.checkpoint_config.store_url = store_url;
        self
    }

    /// Set the checkpoint directory
    pub fn set_checkpoint_dir(mut self, dir: Path) -> Self {
        self.checkpoint_config.dir = dir;
        self
    }

    /// Set the seed of the pseudo-random priorities (default: 42). The same
    /// graph with the same seed always gives the same set; another seed
    /// usually gives another set.
    pub fn set_seed(mut self, v: u64) -> Self {
        self.random_seed = v;
        self
    }

    /// Run the MIS.
    ///
    /// The result is written out-of-core as parquet into `output` (a directory
    /// URI such as `file:///path/to/dir/`) as a single [`VERTEX_ID`] column
    /// listing the vertices in the computed maximal independent set. Returns
    /// the number of rounds performed.
    ///
    /// Self-loops, parallel edges and edge directions do not change the
    /// result. A vertex without edges is always in the set. Edges whose
    /// endpoints are not in the vertices are ignored.
    pub async fn run(self, ctx: &SessionContext, output: &str) -> Result<usize> {
        let gf_config = ctx
            .state()
            .config()
            .options()
            .extensions
            .get::<GraphFramesConfig>()
            .cloned()
            .unwrap_or_default();

        let ctx = &scoped_ctx(ctx, gf_config.prefer_smj);
        self.checkpoint_config.validate_output(output)?;

        let run_id = Uuid::new_v4().to_string();
        log::info!("start MIS with run-id {run_id}");

        let ckpt_base = self.checkpoint_config.dir.clone().join(run_id.clone());
        let store_url = self.checkpoint_config.store_url.clone();

        // a) remaining edges b) remaining vertices c) members elected per round
        let mut edges_ckptr =
            ParquetCheckpointer::new(store_url.clone(), ckpt_base.clone().join("edges"));
        let mut vertex_ckptr =
            ParquetCheckpointer::new(store_url.clone(), ckpt_base.clone().join("vertices"));
        let mut members_ckptr =
            ParquetCheckpointer::new(store_url.clone(), ckpt_base.clone().join("members"));

        // Remaining vertices: initially all of them.
        let mut remaining = vertex_ckptr
            .push(
                ctx,
                "0",
                self.graph
                    .vertices
                    .clone()
                    .select(vec![col(VERTEX_ID).alias(MIS_V)])?,
            )
            .await?;

        // Symmetrize + dedup edges so the graph is treated as undirected and
        // simple. Only the endpoints are needed (and `symmetrize`'s reversed
        // half is a 2-column projection, so extra columns would break the
        // union).
        let mut edges = edges_ckptr
            .push(
                ctx,
                "0",
                symmetrize(
                    &self
                        .graph
                        .edges
                        .clone()
                        .select_columns(&[EDGE_SRC, EDGE_DST])?,
                    true,
                    None,
                )?,
            )
            .await?;

        let mut cnt_v_left = remaining.clone().count().await?;
        let mut cnt_e_left = edges.clone().count().await?;
        log::info!("MIS starts with {cnt_v_left} vertices and {cnt_e_left} directed edges");

        let mut rng = StdRng::seed_from_u64(self.random_seed);
        // Lazy, checkpoint-backed frames of the members elected in each round.
        let mut members_per_round: Vec<DataFrame> = Vec::new();
        let mut round = 0usize;

        // Invariant at the top of the loop: every edge in `edges` has both
        // endpoints in `remaining` (except, in the first round, edges whose
        // endpoints are not vertices at all, which never send nor elect).
        while cnt_e_left > 0 {
            round += 1;
            let round_seed = rng.random::<i64>();

            // ---- priorities of the remaining vertices ----
            let keyed = remaining.clone().select(vec![
                col(MIS_V),
                mix64_expr(col(MIS_V), round_seed).alias(MIS_KEY),
            ])?;

            // ---- lowest priority among the remaining neighbours ----
            // A removed vertex is not in `keyed`, so it sends nothing.
            let nbr_min = edges
                .clone()
                .join(keyed.clone(), JoinType::Inner, &[EDGE_SRC], &[MIS_V], None)?
                .aggregate(
                    vec![col(EDGE_DST)],
                    vec![min(col(MIS_KEY)).alias(MIS_NBR_KEY)],
                )?;

            // ---- local minima join the set ----
            // A vertex receiving nothing has no remaining neighbour. Priorities
            // are distinct within a round, so two neighbours never both win.
            let members = members_ckptr
                .push(
                    ctx,
                    &round.to_string(),
                    keyed
                        .join(nbr_min, JoinType::Left, &[MIS_V], &[EDGE_DST], None)?
                        .filter(
                            col(MIS_NBR_KEY)
                                .is_null()
                                .or(col(MIS_KEY).lt(col(MIS_NBR_KEY))),
                        )?
                        .select(vec![col(MIS_V)])?,
                )
                .await?;
            members_per_round.push(members.clone());

            // ---- remove the members and their neighbours ----
            // The symmetrized edges make one direction sufficient. Duplicates
            // in `neighbors` are harmless for the anti join.
            let members_r = members.with_column_renamed(MIS_V, MIS_RIGHT_V)?;
            let neighbors = edges
                .clone()
                .join(
                    members_r.clone(),
                    JoinType::Inner,
                    &[EDGE_SRC],
                    &[MIS_RIGHT_V],
                    None,
                )?
                .select(vec![col(EDGE_DST).alias(MIS_RIGHT_V)])?;
            remaining = vertex_ckptr
                .push(
                    ctx,
                    &round.to_string(),
                    remaining
                        .clone()
                        .join(
                            members_r,
                            JoinType::LeftAnti,
                            &[MIS_V],
                            &[MIS_RIGHT_V],
                            None,
                        )?
                        .join(
                            neighbors,
                            JoinType::LeftAnti,
                            &[MIS_V],
                            &[MIS_RIGHT_V],
                            None,
                        )?,
                )
                .await?;

            // ---- contract edges: keep only edges among remaining vertices ----
            let remaining_r = remaining.clone().with_column_renamed(MIS_V, MIS_RIGHT_V)?;
            edges = edges_ckptr
                .push(
                    ctx,
                    &round.to_string(),
                    edges
                        .clone()
                        .join(
                            remaining_r.clone(),
                            JoinType::LeftSemi,
                            &[EDGE_SRC],
                            &[MIS_RIGHT_V],
                            None,
                        )?
                        .join(
                            remaining_r,
                            JoinType::LeftSemi,
                            &[EDGE_DST],
                            &[MIS_RIGHT_V],
                            None,
                        )?,
                )
                .await?;

            cnt_v_left = remaining.clone().count().await?;
            cnt_e_left = edges.clone().count().await?;
            log::info!(
                "round {round} done, {cnt_v_left} vertices, {cnt_e_left} directed edges left in the graph"
            );

            // When a frame comes back empty, the checkpointer returns its
            // in-memory plan, which still references the previous checkpoints.
            // Such frames are never read after the loop (an empty `remaining`
            // is skipped below, `edges` is not used), but only evict while
            // the loop continues to keep every reachable plan valid.
            if cnt_e_left > 0 {
                vertex_ckptr.evict_all_but_latest_n(ctx, 1).await?;
                edges_ckptr.evict_all_but_latest_n(ctx, 1).await?;
            }
        }

        log::info!("MIS converged after {round} rounds.");

        // No edge is left among the remaining vertices: they are pairwise
        // non-adjacent and all join the set.
        if cnt_v_left > 0 {
            members_per_round.push(remaining);
        }

        if let Some(result) = members_per_round
            .into_iter()
            .reduce(|acc, df| acc.union(df).expect("MIS member frames share one schema"))
        {
            result
                .select(vec![col(MIS_V).alias(VERTEX_ID)])?
                .write_parquet(output, DataFrameWriteOptions::new(), None)
                .await?;
        }

        vertex_ckptr.purge(ctx).await?;
        edges_ckptr.purge(ctx).await?;
        members_ckptr.purge(ctx).await?;

        Ok(round)
    }
}

impl GraphFrame {
    /// Constructs an [`MISBuilder`] that computes a (randomized) maximal
    /// independent set using Luby's random-priority algorithm.
    ///
    /// The result is written out-of-core to a user-supplied directory as
    /// parquet (a single `id` column with the selected vertices).
    ///
    /// # Example
    /// ```
    /// use datafusion::dataframe;
    /// use datafusion::prelude::SessionContext;
    /// use graphframes_rs::{GraphFrame, VERTEX_ID, EDGE_SRC, EDGE_DST};
    /// # async fn run() -> datafusion::error::Result<()> {
    /// let vertices = dataframe!(VERTEX_ID => vec![1i64, 2i64, 3i64])?;
    /// let edges = dataframe!(EDGE_SRC => vec![1i64, 2i64], EDGE_DST => vec![2i64, 3i64])?;
    /// let graph = GraphFrame::try_new(vertices, edges)?;
    /// let ctx = SessionContext::new();
    /// // `output` must be a directory URI, e.g. "file:///tmp/mis_out/".
    /// graph.maximal_independent_set().set_seed(7).run(&ctx, "file:///tmp/mis_out/").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn maximal_independent_set(&self) -> MISBuilder<'_> {
        MISBuilder::new(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EDGE_DST;
    use datafusion::arrow::array::Int64Array;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::collections::HashSet;
    use std::fs;
    use std::path::PathBuf;
    use std::process::id;
    use std::sync::atomic::{AtomicU64, Ordering};
    use url::Url;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_dir(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("graphframes_mis_test_{}_{n}_{label}", id()));
        fs::create_dir_all(&dir).expect("failed to create unique temp dir");
        dir
    }

    /// RAII guard that recursively removes the temp directory when dropped.
    struct TempGuard(PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Builds a fresh `SessionContext`, a non-overlapping checkpoint dir and a
    /// `file://` output URI, plus a `TempGuard` that cleans up on drop.
    fn setup(label: &str) -> Result<(SessionContext, Path, String, TempGuard)> {
        let parent = unique_temp_dir(label);
        let checkpoint_root = parent.join("checkpoints");
        let output_root = parent.join("output");
        fs::create_dir_all(&checkpoint_root).expect("failed to create checkpoint dir");
        fs::create_dir_all(&output_root).expect("failed to create output dir");

        let checkpoint_dir = Path::from_filesystem_path(&checkpoint_root)
            .expect("checkpoint dir must be convertible to object_store path");
        let output_uri = Url::from_directory_path(&output_root)
            .expect("output dir must be convertible to file:// URL")
            .to_string();

        let ctx = SessionContext::new();
        Ok((ctx, checkpoint_dir, output_uri, TempGuard(parent)))
    }

    /// Runs MIS on `graph`, then reads the result back and returns the set of
    /// selected vertex ids. For an empty graph (no output files written) this
    /// returns an empty set without attempting to read the empty directory.
    async fn run_and_collect(graph: &GraphFrame, label: &str) -> Result<HashSet<i64>> {
        let (ctx, checkpoint_dir, output_uri, _guard) = setup(label)?;
        graph
            .maximal_independent_set()
            .set_checkpoint_dir(checkpoint_dir)
            .run(&ctx, &output_uri)
            .await?;

        let output_path = Url::parse(&output_uri)
            .expect("valid file:// URL")
            .to_file_path()
            .expect("output URI is a file:// path");
        let has_files = fs::read_dir(&output_path)
            .map(|it| {
                it.filter_map(core::result::Result::ok)
                    .any(|e| e.file_name() != ".DS_Store")
            })
            .unwrap_or(false);
        if !has_files {
            return Ok(HashSet::new());
        }

        let df = ctx
            .read_parquet(&output_uri, ParquetReadOptions::default())
            .await?;
        let batches = df.collect().await?;
        let mut ids = HashSet::new();
        for batch in &batches {
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column is Int64");
            for i in 0..arr.len() {
                ids.insert(arr.value(i));
            }
        }
        Ok(ids)
    }

    /// Collects all (src, dst) edges of `graph` into a Rust vector.
    async fn collect_edges(graph: &GraphFrame) -> Result<Vec<(i64, i64)>> {
        let batches = graph.edges().clone().collect().await?;
        let mut out = Vec::new();
        for batch in &batches {
            let src = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("src is Int64");
            let dst = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("dst is Int64");
            for i in 0..src.len() {
                out.push((src.value(i), dst.value(i)));
            }
        }
        Ok(out)
    }

    /// Collects all vertex ids of `graph` into a Rust set.
    async fn collect_vertices(graph: &GraphFrame) -> Result<HashSet<i64>> {
        let batches = graph.vertices().clone().collect().await?;
        let mut out = HashSet::new();
        for batch in &batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id is Int64");
            for i in 0..ids.len() {
                out.insert(ids.value(i));
            }
        }
        Ok(out)
    }

    /// Independence: no edge of `graph` (other than a self-loop) has both
    /// endpoints in the set. (The graph is treated as undirected, so
    /// direction does not matter.)
    async fn is_independent(graph: &GraphFrame, mis: &HashSet<i64>) -> Result<bool> {
        for (s, d) in collect_edges(graph).await? {
            // Self-loops are ignored by the algorithm.
            if s != d && mis.contains(&s) && mis.contains(&d) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Maximality: every vertex NOT in the set has at least one neighbour that
    /// IS in the set (so no further vertex can be added without breaking
    /// independence). Isolated vertices must therefore be in the set.
    async fn is_maximal(graph: &GraphFrame, mis: &HashSet<i64>) -> Result<bool> {
        let all = collect_vertices(graph).await?;
        let edges = collect_edges(graph).await?;
        for v in &all {
            if mis.contains(v) {
                continue;
            }
            let covered = edges
                .iter()
                .any(|(s, d)| (s == v && mis.contains(d)) || (d == v && mis.contains(s)));
            if !covered {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // --- deterministic-size cases -------------------------------------------

    #[tokio::test]
    async fn test_empty_graph() -> Result<()> {
        let vertices = dataframe!(VERTEX_ID => Vec::<i64>::new())?;
        let edges = dataframe!(EDGE_SRC => Vec::<i64>::new(), EDGE_DST => Vec::<i64>::new())?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "empty").await?;
        assert!(mis.is_empty(), "MIS of empty graph should be empty");
        Ok(())
    }

    #[tokio::test]
    async fn test_single_vertex() -> Result<()> {
        let vertices = dataframe!(VERTEX_ID => vec![0i64])?;
        let edges = dataframe!(EDGE_SRC => Vec::<i64>::new(), EDGE_DST => Vec::<i64>::new())?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "single").await?;
        assert_eq!(mis.len(), 1, "MIS of single vertex graph has size 1");
        assert!(mis.contains(&0), "MIS should contain the only vertex 0");
        Ok(())
    }

    #[tokio::test]
    async fn test_disconnected_vertices() -> Result<()> {
        let n = 5i64;
        let ids: Vec<i64> = (0..n).collect();
        let vertices = dataframe!(VERTEX_ID => ids)?;
        let edges = dataframe!(EDGE_SRC => Vec::<i64>::new(), EDGE_DST => Vec::<i64>::new())?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "disconnected").await?;
        assert_eq!(
            mis.len(),
            n as usize,
            "MIS of an edge-less graph should contain every vertex"
        );
        assert!(is_independent(&graph, &mis).await?);
        assert!(is_maximal(&graph, &mis).await?);
        Ok(())
    }

    #[tokio::test]
    async fn test_complete_graph_k5() -> Result<()> {
        let ids: Vec<i64> = (0..5).collect();
        let vertices = dataframe!(VERTEX_ID => ids)?;
        let mut es = Vec::new();
        let mut ed = Vec::new();
        for i in 0..5i64 {
            for j in (i + 1)..5i64 {
                es.push(i);
                ed.push(j);
            }
        }
        let edges = dataframe!(EDGE_SRC => es, EDGE_DST => ed)?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "complete_k5").await?;
        assert_eq!(
            mis.len(),
            1,
            "MIS of a complete graph should contain exactly one vertex"
        );
        assert!(is_independent(&graph, &mis).await?);
        assert!(is_maximal(&graph, &mis).await?);
        Ok(())
    }

    // --- invariant-only cases (random outcome, but always valid) -------------

    #[tokio::test]
    async fn test_isolated_vertices_are_included() -> Result<()> {
        // Vertices 2 and 3 are isolated; 0 and 1 are linked by a single edge.
        let vertices = dataframe!(VERTEX_ID => vec![0i64, 1, 2, 3])?;
        let edges = dataframe!(EDGE_SRC => vec![0i64], EDGE_DST => vec![1i64])?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "isolated").await?;
        // The two isolated vertices must always be in the MIS, plus exactly one
        // endpoint of the lone edge.
        assert!(mis.contains(&2), "isolated vertex 2 should be in the MIS");
        assert!(mis.contains(&3), "isolated vertex 3 should be in the MIS");
        assert_eq!(
            mis.len(),
            3,
            "MIS should contain the 2 isolated + 1 of the edge"
        );
        assert!(is_independent(&graph, &mis).await?);
        assert!(is_maximal(&graph, &mis).await?);
        Ok(())
    }

    #[tokio::test]
    async fn test_path_graph_invariants() -> Result<()> {
        // A path 1-2-3-4-5-6: MIS size is 3, but the exact members depend on
        // the random draws. Assert only the structural invariants.
        let vertices = dataframe!(VERTEX_ID => vec![1i64, 2, 3, 4, 5, 6])?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 2, 3, 4, 5],
            EDGE_DST => vec![2i64, 3, 4, 5, 6],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "path").await?;
        assert!(
            is_independent(&graph, &mis).await?,
            "result must be independent"
        );
        assert!(is_maximal(&graph, &mis).await?, "result must be maximal");
        Ok(())
    }

    #[tokio::test]
    async fn test_friends_graph_invariants() -> Result<()> {
        // A small "social" graph with a triangle and a couple of branches.
        let vertices = dataframe!(
            VERTEX_ID => vec![1i64, 2, 3, 4, 5, 6, 7],
            "name" => vec!["a", "b", "c", "d", "e", "f", "g"],
        )?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 1, 2, 2, 3, 4, 4, 6],
            EDGE_DST => vec![2i64, 3, 3, 4, 5, 5, 6, 7],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "friends").await?;
        assert!(
            is_independent(&graph, &mis).await?,
            "result must be independent"
        );
        assert!(is_maximal(&graph, &mis).await?, "result must be maximal");
        assert!(
            !mis.is_empty(),
            "a non-empty connected graph should yield a non-empty MIS"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_cycle_graph_invariants() -> Result<()> {
        // A 6-cycle: no leaves, so every vertex has degree 2.
        let vertices = dataframe!(VERTEX_ID => vec![1i64, 2, 3, 4, 5, 6])?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 2, 3, 4, 5, 6],
            EDGE_DST => vec![2i64, 3, 4, 5, 6, 1],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "cycle").await?;
        assert!(
            is_independent(&graph, &mis).await?,
            "result must be independent"
        );
        assert!(is_maximal(&graph, &mis).await?, "result must be maximal");
        // A 6-cycle admits maximal independent sets of size 2 (e.g. {1,4}) or 3
        // (e.g. {1,3,5}); the random outcome must fall in that range.
        assert!(
            (2..=3).contains(&mis.len()),
            "MIS of a 6-cycle should have 2 or 3 vertices, got {}",
            mis.len()
        );
        Ok(())
    }

    /// Regression test for the column-naming bug: the algorithm must actually
    /// run to completion on a graph with linked vertices (the original
    /// implementation failed at join planning with `DuplicateQualifiedField`).
    #[tokio::test]
    async fn test_runs_on_linked_graph() -> Result<()> {
        let vertices = dataframe!(VERTEX_ID => vec![1i64, 2, 3])?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 2],
            EDGE_DST => vec![2i64, 3],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let iters = {
            let (ctx, checkpoint_dir, output_uri, _guard) = setup("linked")?;
            graph
                .maximal_independent_set()
                .set_checkpoint_dir(checkpoint_dir)
                .run(&ctx, &output_uri)
                .await?
        };
        assert!(
            iters > 0,
            "a linked graph should take at least one iteration"
        );
        Ok(())
    }

    /// Runs MIS with a given seed and returns the selected ids.
    async fn run_with_seed(graph: &GraphFrame, label: &str, seed: u64) -> Result<HashSet<i64>> {
        let (ctx, checkpoint_dir, output_uri, _guard) = setup(label)?;
        graph
            .maximal_independent_set()
            .set_seed(seed)
            .set_checkpoint_dir(checkpoint_dir)
            .run(&ctx, &output_uri)
            .await?;
        let df = ctx
            .read_parquet(&output_uri, ParquetReadOptions::default())
            .await?;
        let mut ids = HashSet::new();
        for batch in &df.collect().await? {
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column is Int64");
            ids.extend(arr.values().iter().copied());
        }
        Ok(ids)
    }

    /// A pseudo-random graph with `n` vertices, `m` edges, some self-loops,
    /// duplicates and isolated vertices.
    fn random_graph(n: i64, m: usize, seed: u64) -> Result<GraphFrame> {
        let mut rng = StdRng::seed_from_u64(seed);
        let ids: Vec<i64> = (0..n).collect();
        let mut es = Vec::with_capacity(m);
        let mut ed = Vec::with_capacity(m);
        // Leave the last 10% of the vertices without edges.
        let hi = n - n / 10;
        for _ in 0..m {
            es.push(rng.random_range(0..hi));
            ed.push(rng.random_range(0..hi));
        }
        let vertices = dataframe!(VERTEX_ID => ids)?;
        let edges = dataframe!(EDGE_SRC => es, EDGE_DST => ed)?;
        GraphFrame::try_new(vertices, edges)
    }

    #[tokio::test]
    async fn test_same_seed_is_deterministic() -> Result<()> {
        let graph = random_graph(300, 1200, 1)?;
        let a = run_with_seed(&graph, "det_a", 5).await?;
        let b = run_with_seed(&graph, "det_b", 5).await?;
        assert_eq!(a, b, "the same seed must give the same set");
        assert!(is_independent(&graph, &a).await?);
        assert!(is_maximal(&graph, &a).await?);
        Ok(())
    }

    #[tokio::test]
    async fn test_random_graphs_many_seeds() -> Result<()> {
        let graph = random_graph(500, 2000, 2)?;
        let mut distinct = HashSet::new();
        for seed in 0..5u64 {
            let mis = run_with_seed(&graph, &format!("seeds_{seed}"), seed).await?;
            assert!(is_independent(&graph, &mis).await?, "seed {seed}");
            assert!(is_maximal(&graph, &mis).await?, "seed {seed}");
            let mut sorted: Vec<i64> = mis.into_iter().collect();
            sorted.sort_unstable();
            distinct.insert(sorted);
        }
        assert!(
            distinct.len() > 1,
            "different seeds should give different sets"
        );
        Ok(())
    }

    /// Edges whose endpoints are not vertices are ignored.
    #[tokio::test]
    async fn test_dangling_edges_are_ignored() -> Result<()> {
        let vertices = dataframe!(VERTEX_ID => vec![1i64, 2, 3])?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 2, 3, 9],
            EDGE_DST => vec![2i64, 100, 101, 3],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;
        let mis = run_and_collect(&graph, "dangling").await?;
        // Only 1-2 is a real edge, so 3 always joins plus one of {1, 2}.
        assert!(mis.contains(&3));
        assert_eq!(mis.len(), 2);
        assert!(mis.iter().all(|v| [1, 2, 3].contains(v)));
        Ok(())
    }

    /// Regression test for the edge-projection bug: `symmetrize` must not be
    /// fed the raw (attributed) edge frame, both to avoid a union-schema crash
    /// and to keep the edge checkpoint at just `[src, dst]`. MIS must run to
    /// completion on a graph whose edges carry extra attribute columns and
    /// still produce a valid (independent + maximal) set.
    #[tokio::test]
    async fn test_graph_with_edge_attributes() -> Result<()> {
        let vertices = dataframe!(
            VERTEX_ID => vec![1i64, 2, 3, 4, 5, 6],
            "name" => vec!["a", "b", "c", "d", "e", "f"],
        )?;
        let edges = dataframe!(
            EDGE_SRC => vec![1i64, 2, 3, 4, 5],
            EDGE_DST => vec![2i64, 3, 4, 5, 6],
            "weight" => vec![0.1f64, 0.2, 0.3, 0.4, 0.5],
            "label" => vec!["e1", "e2", "e3", "e4", "e5"],
        )?;
        let graph = GraphFrame::try_new(vertices, edges)?;

        let mis = run_and_collect(&graph, "attributed").await?;
        assert!(
            is_independent(&graph, &mis).await?,
            "result must be independent"
        );
        assert!(is_maximal(&graph, &mis).await?, "result must be maximal");
        assert!(!mis.is_empty());
        Ok(())
    }
}
