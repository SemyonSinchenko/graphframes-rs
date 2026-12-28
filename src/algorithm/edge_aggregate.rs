//! `EdgeAggregateExec`: fused "merge-join state with edges by `src`, then group by `dst`".
//!
//! This is the message-passing step of Pregel (`state ⋈(id = src) edges → GROUP BY dst`)
//! as one physical operator. Compared to `SortMergeJoin → Projection → Aggregate(Partial)
//! → Repartition → Aggregate(Final)` it:
//!
//! * never materializes the joined triplets (only `(dst, payload)` is gathered);
//! * evaluates the message once per *source vertex* instead of once per edge;
//! * skips the partial aggregation (useless here: `dst` is scattered over all `src`
//!   partitions, so DataFusion's probe disables it anyway);
//! * groups with a compact, prefetching `i64 → group` table ([`DenseKeyTable`]), which is
//!   several times faster than the generic group-by table on graph-sized key sets;
//! * emits its output hash-partitioned by the key with exactly the hash `RepartitionExec`
//!   uses and sorted inside every partition, so the following Pregel update join (state
//!   left-join messages) needs neither a shuffle nor a sort.
//!
//! # Execution
//!
//! `N` producer tasks (one per input partition) stream-merge the co-partitioned, sorted
//! inputs and route `(dst, payload)` chunks to `N` consumer tasks by `hash(dst) % N`.
//! Consumers run as independent tasks (they do not wait for the downstream operator to
//! poll them), so the operator cannot deadlock however its output partitions are polled.
//!
//! # Memory
//!
//! * Every consumer accounts its group table and accumulators in a spillable
//!   [`MemoryReservation`]. When the pool refuses to grow it, the consumer writes its
//!   partial aggregation state (`GroupsAccumulator::state`) sorted by key as a spill run
//!   and starts over. At the end, the runs are merged with DataFusion's multi-level
//!   spill merge and the partial states are combined by a streaming sorted
//!   merge-aggregation; the output keeps its partitioning and order.
//! * The exchange between producers and consumers is bounded (chunks are capped both in
//!   rows and bytes, channels are bounded) and accounted as a fixed, non-spillable
//!   reservation of `2 · N² · CHUNK_BYTES`.
//! * The streaming inputs themselves (one state batch + one edge batch per producer) are
//!   not accounted, like in every other DataFusion streaming operator.
//!
//! # Contract
//!
//! * `state`: column 0 is the non-null `Int64` vertex key; the remaining columns are the
//!   per-source message payload. `edges`: columns 0/1 are the non-null `Int64` `src` and
//!   `dst` (a null `dst` is dropped, as an inner join + left join would do).
//! * The operator *requires* both inputs to be co-partitioned on their keys and sorted
//!   ascending; the physical optimizer inserts repartitions/sorts when the inputs do not
//!   already provide that (for Pregel checkpoints written by `push_pre_sorted` nothing is
//!   inserted). Sortedness and non-null keys are additionally verified at runtime.
//! * Aggregate arguments are evaluated against the `state` schema with column 0 holding
//!   the destination key.

use std::fmt;
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{Array, ArrayRef, AsArray, Int64Array, RecordBatch, UInt32Array};
use datafusion::arrow::compute::{
    SortOptions, concat_batches, sort_to_indices, take, take_record_batch,
};
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::hash_utils::create_hashes;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column as LogicalColumn, DFSchema};
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{EmitTo, Expr, GroupsAccumulator, LogicalPlan, TableType};
use datafusion::physical_expr::aggregate::{AggregateFunctionExpr, LoweredAggregateBuilder};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, GroupsAccumulatorAdapter, LexOrdering, LexRequirement,
    OrderingRequirements, Partitioning, PhysicalExpr, PhysicalSortExpr, PhysicalSortRequirement,
};
use datafusion::physical_plan::distribution_requirements::InputDistributionRequirements;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, SpillMetrics,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::REPARTITION_RANDOM_STATE;
use datafusion::physical_plan::sorts::streaming_merge::{SortedSpillFile, StreamingMergeBuilder};
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use datafusion::prelude::{DataFrame, SessionContext, col};
use futures::{StreamExt, TryStreamExt};
use tokio::sync::{mpsc, oneshot};

/// Target rows per exchanged chunk.
const CHUNK_ROWS: usize = 16 * 1024;
/// Upper bound of bytes per exchanged chunk (wide payloads such as sketches or arrays).
const CHUNK_BYTES: usize = 256 * 1024;

type Chunk = Result<RecordBatch>;

// ============================================================================
// Routing: must match `RepartitionExec` (`hash(key) % N` with REPARTITION_RANDOM_STATE)
// so the output can declare `Partitioning::Hash([key], N)` and be co-partitioned with
// data written through `RepartitionExec` (e.g. `push_pre_sorted` checkpoints).
// ============================================================================

/// Output partition for every row of `keys`.
pub(crate) fn route(keys: &ArrayRef, n: usize, hashes: &mut Vec<u64>) -> Result<()> {
    hashes.clear();
    hashes.resize(keys.len(), 0);
    create_hashes([keys], REPARTITION_RANDOM_STATE.random_state(), hashes)?;
    let n = n as u64;
    hashes.iter_mut().for_each(|h| *h %= n);
    Ok(())
}

// ============================================================================
// Operator
// ============================================================================

pub(crate) struct EdgeAggregateExec {
    state: Arc<dyn ExecutionPlan>,
    edges: Arc<dyn ExecutionPlan>,
    aggr: Vec<Arc<AggregateFunctionExpr>>,
    schema: SchemaRef,
    /// `[key, state fields of every aggregate...]`: the layout of spill runs.
    spill_schema: SchemaRef,
    props: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    shared: Arc<Mutex<Option<Shared>>>,
}

/// Per-execution state shared by the `N` output partitions.
struct Shared {
    outputs: Vec<Option<oneshot::Receiver<Result<SendableRecordBatchStream>>>>,
    tasks: Arc<Tasks>,
}

/// Keeps producer/consumer tasks alive (aborted on drop) and the exchange reservation.
struct Tasks {
    _tasks: Vec<SpawnedTask<()>>,
    _exchange: MemoryReservation,
}

impl fmt::Debug for EdgeAggregateExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EdgeAggregateExec")
    }
}

impl DisplayAs for EdgeAggregateExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        let names: Vec<&str> = self.aggr.iter().map(|a| a.name()).collect();
        write!(f, "EdgeAggregateExec: aggr=[{}]", names.join(", "))
    }
}

fn key_column(schema: &Schema, idx: usize, what: &str) -> Result<Arc<dyn PhysicalExpr>> {
    let field = schema.fields().get(idx).ok_or_else(|| {
        DataFusionError::Plan(format!(
            "EdgeAggregateExec: {what} column #{idx} is missing"
        ))
    })?;
    if field.data_type() != &DataType::Int64 {
        return Err(DataFusionError::Plan(format!(
            "EdgeAggregateExec: {what} column must be Int64, got {}",
            field.data_type()
        )));
    }
    Ok(Arc::new(Column::new(field.name(), idx)))
}

fn asc() -> SortOptions {
    SortOptions::new(false, true)
}

impl EdgeAggregateExec {
    pub(crate) fn try_new(
        state: Arc<dyn ExecutionPlan>,
        edges: Arc<dyn ExecutionPlan>,
        aggr: Vec<Arc<AggregateFunctionExpr>>,
    ) -> Result<Self> {
        if aggr.is_empty() {
            return Err(DataFusionError::Plan(
                "EdgeAggregateExec: at least one aggregate is required".into(),
            ));
        }
        let state_schema = state.schema();
        key_column(&state_schema, 0, "state key")?;
        key_column(&edges.schema(), 0, "edges src")?;
        key_column(&edges.schema(), 1, "edges dst")?;

        let key_field = Field::new(state_schema.field(0).name(), DataType::Int64, false);
        let mut fields = vec![Arc::new(key_field.clone())];
        fields.extend(aggr.iter().map(|a| a.field()));
        let schema = Arc::new(Schema::new(fields));

        let mut spill_fields = vec![Arc::new(key_field)];
        for a in &aggr {
            spill_fields.extend(a.state_fields()?);
        }
        let spill_schema = Arc::new(Schema::new(spill_fields));

        let n = state.output_partitioning().partition_count();
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(0).name(), 0));
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new(Arc::clone(&key), asc())])
            .expect("non-empty ordering");
        let eq = EquivalenceProperties::new_with_orderings(Arc::clone(&schema), [ordering]);
        let props = PlanProperties::new(
            eq,
            Partitioning::Hash(vec![key], n),
            EmissionType::Final,
            Boundedness::Bounded,
        );
        Ok(Self {
            state,
            edges,
            aggr,
            schema,
            spill_schema,
            props: Arc::new(props),
            metrics: ExecutionPlanMetricsSet::new(),
            shared: Arc::new(Mutex::new(None)),
        })
    }

    /// A fresh (not yet executed) copy of this operator.
    pub(crate) fn fresh(&self) -> Result<Self> {
        Self::try_new(
            Arc::clone(&self.state),
            Arc::clone(&self.edges),
            self.aggr.clone(),
        )
    }

    fn keys(&self) -> Result<[Arc<dyn PhysicalExpr>; 2]> {
        Ok([
            key_column(&self.state.schema(), 0, "state key")?,
            key_column(&self.edges.schema(), 0, "edges src")?,
        ])
    }

    /// Spawn producers and consumers for one execution of the operator.
    fn start(&self, ctx: &Arc<TaskContext>) -> Result<Shared> {
        let n = self.state.output_partitioning().partition_count();
        let ne = self.edges.output_partitioning().partition_count();
        if n != ne {
            return Err(DataFusionError::Internal(format!(
                "EdgeAggregateExec: inputs are not co-partitioned ({n} vs {ne} partitions)"
            )));
        }

        // bounded exchange: ≤ N pending buffers per producer + a channel of N chunks per
        // consumer, each chunk ≤ CHUNK_BYTES (+ one row of slack)
        let exchange =
            MemoryConsumer::new("EdgeAggregateExec[exchange]").register(ctx.memory_pool());
        exchange.grow(2 * n * n * CHUNK_BYTES);

        let (txs, rxs): (Vec<_>, Vec<_>) = (0..n).map(|_| mpsc::channel::<Chunk>(n)).unzip();
        let mut tasks = Vec::with_capacity(2 * n);
        let mut outputs = Vec::with_capacity(n);

        for (p, rx) in rxs.into_iter().enumerate() {
            let (out_tx, out_rx) = oneshot::channel();
            outputs.push(Some(out_rx));
            let consumer = Consumer::try_new(self, p, ctx)?;
            tasks.push(SpawnedTask::spawn(async move {
                let _ = out_tx.send(consumer.run(rx).await);
            }));
        }
        for j in 0..n {
            let s = self.state.execute(j, Arc::clone(ctx))?;
            let e = self.edges.execute(j, Arc::clone(ctx))?;
            let txs = txs.clone();
            tasks.push(SpawnedTask::spawn(async move {
                if let Err(err) = produce(s, e, &txs).await {
                    let msg = err.to_string();
                    for tx in &txs {
                        let _ = tx
                            .send(Err(DataFusionError::Execution(format!(
                                "EdgeAggregateExec producer {j}: {msg}"
                            ))))
                            .await;
                    }
                }
            }));
        }
        Ok(Shared {
            outputs,
            tasks: Arc::new(Tasks {
                _tasks: tasks,
                _exchange: exchange,
            }),
        })
    }
}

impl ExecutionPlan for EdgeAggregateExec {
    fn name(&self) -> &str {
        "EdgeAggregateExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.state, &self.edges]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for a in &self.aggr {
            for e in a.expressions() {
                if f(&e)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        let [s, e] = self.keys().expect("keys validated in try_new");
        InputDistributionRequirements::co_partitioned(vec![
            Distribution::KeyPartitioned(vec![s]),
            Distribution::KeyPartitioned(vec![e]),
        ])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        let [s, e] = self.keys().expect("keys validated in try_new");
        let req = |k| {
            LexRequirement::new(vec![PhysicalSortRequirement::new(k, Some(asc()))])
                .map(OrderingRequirements::from)
        };
        vec![req(s), req(e)]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false, false]
    }

    // more input partitions = more producers/consumers
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![true, true]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::try_new(
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
            self.aggr.clone(),
        )?))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let (out_rx, tasks) = {
            let mut guard = self.shared.lock().unwrap();
            // first call, or a re-execution once every partition of the previous one
            // was handed out
            let exhausted = guard
                .as_ref()
                .is_some_and(|s| s.outputs.iter().all(Option::is_none));
            if guard.is_none() || exhausted {
                *guard = Some(self.start(&context)?);
            }
            let sh = guard.as_mut().unwrap();
            let rx = sh
                .outputs
                .get_mut(partition)
                .and_then(Option::take)
                .ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "EdgeAggregateExec: partition {partition} executed twice"
                    ))
                })?;
            (rx, Arc::clone(&sh.tasks))
        };
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let fut = async move {
            let out = out_rx.await.map_err(|_| {
                DataFusionError::Execution("EdgeAggregateExec: consumer task vanished".into())
            })??;
            // tasks (and the exchange reservation) live until the output is consumed
            Ok::<_, DataFusionError>(out.map(move |b| {
                let _keep = &tasks;
                b
            }))
        };
        let stream = futures::stream::once(fut)
            .try_flatten()
            .inspect_ok(move |b| baseline.record_output(b.num_rows()));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        )))
    }
}

// ============================================================================
// Producer: streaming merge join of one co-partitioned (state, edges) pair
// ============================================================================

/// Per-consumer output buffers: rows are routed by `hash(dst) % N` and sent once a
/// buffer reaches `CHUNK_ROWS` rows or `CHUNK_BYTES` bytes.
struct Scatter<'a> {
    txs: &'a [mpsc::Sender<Chunk>],
    hashes: Vec<u64>,
    idx: Vec<Vec<u32>>,
    pending: Vec<Vec<RecordBatch>>,
    pending_rows: Vec<usize>,
    pending_bytes: Vec<usize>,
}

impl<'a> Scatter<'a> {
    fn new(txs: &'a [mpsc::Sender<Chunk>]) -> Self {
        let n = txs.len();
        Self {
            txs,
            hashes: Vec::new(),
            idx: vec![Vec::new(); n],
            pending: vec![Vec::new(); n],
            pending_rows: vec![0; n],
            pending_bytes: vec![0; n],
        }
    }

    async fn push(&mut self, chunk: RecordBatch) -> Result<()> {
        let n = self.txs.len();
        route(chunk.column(0), n, &mut self.hashes)?;
        self.idx.iter_mut().for_each(Vec::clear);
        for (i, p) in self.hashes.iter().enumerate() {
            self.idx[*p as usize].push(i as u32);
        }
        for p in 0..n {
            if self.idx[p].is_empty() {
                continue;
            }
            let rows = UInt32Array::from(std::mem::take(&mut self.idx[p]));
            let part = take_record_batch(&chunk, &rows)?;
            self.pending_rows[p] += part.num_rows();
            self.pending_bytes[p] += part.get_array_memory_size();
            self.pending[p].push(part);
            if self.pending_rows[p] >= CHUNK_ROWS || self.pending_bytes[p] >= CHUNK_BYTES {
                self.flush(p).await?;
            }
        }
        Ok(())
    }

    async fn flush(&mut self, p: usize) -> Result<()> {
        if self.pending[p].is_empty() {
            return Ok(());
        }
        let parts = std::mem::take(&mut self.pending[p]);
        self.pending_rows[p] = 0;
        self.pending_bytes[p] = 0;
        let batch = if parts.len() == 1 {
            parts.into_iter().next().unwrap()
        } else {
            concat_batches(&parts[0].schema(), &parts)?
        };
        // an error means the consumer is gone (query cancelled): nothing to do
        let _ = self.txs[p].send(Ok(batch)).await;
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        for p in 0..self.txs.len() {
            self.flush(p).await?;
        }
        Ok(())
    }
}

/// Gather matched rows: `dst` from the edges batch, payload from the state batch.
/// Edges with a null `dst` are dropped (an inner join followed by the left join on the
/// vertex id would drop them too).
fn gather(
    sb: &RecordBatch,
    eb: &RecordBatch,
    s_idx: &mut Vec<u32>,
    e_idx: &mut Vec<u32>,
) -> Result<Option<RecordBatch>> {
    let dst = eb.column(1);
    if dst.null_count() > 0 {
        let mut keep = 0;
        for i in 0..e_idx.len() {
            if dst.is_valid(e_idx[i] as usize) {
                e_idx[keep] = e_idx[i];
                s_idx[keep] = s_idx[i];
                keep += 1;
            }
        }
        e_idx.truncate(keep);
        s_idx.truncate(keep);
    }
    if e_idx.is_empty() {
        return Ok(None);
    }
    let ei = UInt32Array::from(std::mem::take(e_idx));
    let si = UInt32Array::from(std::mem::take(s_idx));
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(sb.num_columns());
    cols.push(take(dst, &ei, None)?);
    for c in &sb.columns()[1..] {
        cols.push(take(c, &si, None)?);
    }
    Ok(Some(RecordBatch::try_new(sb.schema(), cols)?))
}

/// Validate a key column of an input batch: non-null and ascending (also across batches).
fn check_keys(keys: &[i64], nulls: usize, last: &mut Option<i64>, what: &str) -> Result<()> {
    if nulls > 0 {
        return Err(DataFusionError::Execution(format!(
            "EdgeAggregateExec: null {what} keys are not supported"
        )));
    }
    let sorted = keys.is_sorted()
        && match (*last, keys.first()) {
            (Some(l), Some(f)) => l <= *f,
            _ => true,
        };
    if !sorted {
        return Err(DataFusionError::Internal(format!(
            "EdgeAggregateExec: {what} input is not sorted by key"
        )));
    }
    if let Some(l) = keys.last() {
        *last = Some(*l);
    }
    Ok(())
}

async fn next_state(
    s: &mut SendableRecordBatchStream,
    last: &mut Option<i64>,
) -> Result<Option<RecordBatch>> {
    while let Some(b) = s.next().await {
        let b = b?;
        if b.num_rows() == 0 {
            continue;
        }
        let ids = b.column(0);
        check_keys(
            ids.as_primitive::<Int64Type>().values(),
            ids.null_count(),
            last,
            "state",
        )?;
        return Ok(Some(b));
    }
    Ok(None)
}

async fn produce(
    mut s: SendableRecordBatchStream,
    mut e: SendableRecordBatchStream,
    txs: &[mpsc::Sender<Chunk>],
) -> Result<()> {
    let mut out = Scatter::new(txs);
    let res = merge(&mut s, &mut e, &mut out).await;
    out.finish().await?;
    res
}

async fn merge(
    s: &mut SendableRecordBatchStream,
    e: &mut SendableRecordBatchStream,
    out: &mut Scatter<'_>,
) -> Result<()> {
    let (mut s_last, mut e_last) = (None, None);
    let (mut s_idx, mut e_idx) = (Vec::<u32>::new(), Vec::<u32>::new());
    let Some(mut sb) = next_state(s, &mut s_last).await? else {
        return Ok(()); // no sources: no messages
    };
    let mut si = 0usize;

    'edges: while let Some(eb) = e.next().await {
        let eb = eb?;
        let src_arr = eb.column(0).as_primitive::<Int64Type>().clone();
        check_keys(src_arr.values(), src_arr.null_count(), &mut e_last, "edges")?;
        let src = src_arr.values();
        let mut r = 0usize;
        while r < src.len() {
            let k = src[r];
            // advance the state cursor to the first id >= k
            loop {
                if si >= sb.num_rows() {
                    if let Some(c) = gather(&sb, &eb, &mut s_idx, &mut e_idx)? {
                        out.push(c).await?;
                    }
                    match next_state(s, &mut s_last).await? {
                        Some(b) => {
                            sb = b;
                            si = 0;
                        }
                        // no more sources: no further edge can match
                        None => break 'edges,
                    }
                    continue;
                }
                if sb.column(0).as_primitive::<Int64Type>().value(si) < k {
                    si += 1;
                } else {
                    break;
                }
            }
            let v = sb.column(0).as_primitive::<Int64Type>().value(si);
            if v == k {
                while r < src.len() && src[r] == k {
                    e_idx.push(r as u32);
                    s_idx.push(si as u32);
                    r += 1;
                }
            } else {
                // v > k: these sources are filtered out (inactive) or absent
                while r < src.len() && src[r] < v {
                    r += 1;
                }
            }
        }
        if let Some(c) = gather(&sb, &eb, &mut s_idx, &mut e_idx)? {
            out.push(c).await?;
        }
    }
    Ok(())
}

// ============================================================================
// Consumer: group by dst with spilling
// ============================================================================

fn make_accumulators(
    aggr: &[Arc<AggregateFunctionExpr>],
) -> Result<Vec<Box<dyn GroupsAccumulator>>> {
    aggr.iter()
        .map(|a| {
            if a.groups_accumulator_supported() {
                a.create_groups_accumulator()
            } else {
                let a = Arc::clone(a);
                Ok(Box::new(GroupsAccumulatorAdapter::new(move || {
                    a.create_accumulator()
                })) as Box<dyn GroupsAccumulator>)
            }
        })
        .collect()
}

/// Split a batch in compact `batch_size` chunks following the permutation `order`.
fn take_chunks(
    batch: &RecordBatch,
    order: &UInt32Array,
    batch_size: usize,
) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::with_capacity(order.len().div_ceil(batch_size.max(1)));
    let mut off = 0;
    while off < order.len() {
        let len = batch_size.min(order.len() - off);
        out.push(take_record_batch(batch, &order.slice(off, len))?);
        off += len;
    }
    Ok(out)
}

struct Consumer {
    partition: usize,
    aggr: Vec<Arc<AggregateFunctionExpr>>,
    schema: SchemaRef,
    spill_schema: SchemaRef,
    table: DenseKeyTable,
    accs: Vec<Box<dyn GroupsAccumulator>>,
    groups: Vec<usize>,
    reservation: MemoryReservation,
    merge_reservation: MemoryReservation,
    spill_manager: SpillManager,
    runs: Vec<SortedSpillFile>,
    batch_size: usize,
    metrics: ExecutionPlanMetricsSet,
}

impl Consumer {
    fn try_new(op: &EdgeAggregateExec, partition: usize, ctx: &Arc<TaskContext>) -> Result<Self> {
        let pool = ctx.memory_pool();
        let reservation = MemoryConsumer::new(format!("EdgeAggregateExec[{partition}]"))
            .with_can_spill(true)
            .register(pool);
        let merge_reservation =
            MemoryConsumer::new(format!("EdgeAggregateExecMerge[{partition}]")).register(pool);
        let spill_manager = SpillManager::new(
            ctx.runtime_env(),
            SpillMetrics::new(&op.metrics, partition),
            Arc::clone(&op.spill_schema),
        );
        Ok(Self {
            partition,
            aggr: op.aggr.clone(),
            schema: Arc::clone(&op.schema),
            spill_schema: Arc::clone(&op.spill_schema),
            table: DenseKeyTable::with_capacity(1 << 10),
            accs: make_accumulators(&op.aggr)?,
            groups: Vec::new(),
            reservation,
            merge_reservation,
            spill_manager,
            runs: Vec::new(),
            batch_size: ctx.session_config().batch_size(),
            metrics: op.metrics.clone(),
        })
    }

    fn mem_size(&self) -> usize {
        self.table.size()
            + self.groups.capacity() * size_of::<usize>()
            + self.accs.iter().map(|a| a.size()).sum::<usize>()
    }

    async fn run(mut self, mut rx: mpsc::Receiver<Chunk>) -> Result<SendableRecordBatchStream> {
        while let Some(chunk) = rx.recv().await {
            self.update(&chunk?)?;
        }
        drop(rx);
        self.finish()
    }

    fn update(&mut self, chunk: &RecordBatch) -> Result<()> {
        // Pre-flight: account a pending table growth before it happens, otherwise the
        // rehash (old + new slot arrays) would overshoot the reservation by ~2x.
        let rows = chunk.num_rows();
        let peak = self.table.peak_size_for(rows)
            + rows.max(self.groups.capacity()) * size_of::<usize>()
            + self.accs.iter().map(|a| a.size()).sum::<usize>();
        if peak > self.reservation.size() && self.reservation.try_resize(peak).is_err() {
            self.spill()?;
            // a single chunk must always fit; this is the operator's minimum footprint
            self.reservation
                .resize(self.table.peak_size_for(rows) + rows * size_of::<usize>());
        }
        let keys = chunk.column(0).as_primitive::<Int64Type>();
        self.table.intern(keys.values(), &mut self.groups);
        let total = self.table.len();
        for (a, acc) in self.aggr.iter().zip(self.accs.iter_mut()) {
            let vals = a
                .expressions()
                .iter()
                .map(|e| e.evaluate(chunk)?.into_array(chunk.num_rows()))
                .collect::<Result<Vec<_>>>()?;
            acc.update_batch(&vals, &self.groups, None, total)?;
        }
        if self.reservation.try_resize(self.mem_size()).is_err() {
            self.spill()?;
            // after spilling only the (empty) table is left; account it regardless
            self.reservation.resize(self.mem_size());
        }
        Ok(())
    }

    /// Write the partial aggregation state as a run sorted by key and reset.
    fn spill(&mut self) -> Result<()> {
        if self.table.len() == 0 {
            return Ok(());
        }
        log::info!(
            "EdgeAggregateExec[{}]: spilling {} groups ({} bytes reserved)",
            self.partition,
            self.table.len(),
            self.reservation.size()
        );
        // keys are moved out (not copied); the slot array is kept for the next run, the
        // pool already granted it and regrowing would only churn the allocator
        let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(self.table.take_keys()))];
        self.table.clear();
        for acc in self.accs.iter_mut() {
            cols.extend(acc.state(EmitTo::All)?);
        }
        self.accs = make_accumulators(&self.aggr)?;
        self.groups = Vec::new();
        let batch = RecordBatch::try_new(Arc::clone(&self.spill_schema), cols)?;
        // the state arrays replace the accumulators in the reservation
        self.reservation
            .resize(self.table.size() + batch.get_array_memory_size());
        let order = sort_to_indices(batch.column(0), Some(asc()), None)?;

        let mut file = self
            .spill_manager
            .create_in_progress_file(&format!("EdgeAggregateExec[{}]", self.partition))?;
        let mut max_batch = 0;
        let mut off = 0;
        while off < order.len() {
            let len = self.batch_size.min(order.len() - off);
            let chunk = take_record_batch(&batch, &order.slice(off, len))?;
            max_batch = max_batch.max(chunk.get_array_memory_size());
            file.append_batch(&chunk)?;
            off += len;
        }
        if let Some(file) = file.finish()? {
            self.runs.push(SortedSpillFile {
                file,
                max_record_batch_memory: max_batch,
            });
        }
        Ok(())
    }

    fn finish(mut self) -> Result<SendableRecordBatchStream> {
        if self.runs.is_empty() {
            return self.finish_in_memory();
        }
        self.spill()?;
        self.reservation.free();

        let key: Arc<dyn PhysicalExpr> =
            Arc::new(Column::new(self.spill_schema.field(0).name(), 0));
        let ordering =
            LexOrdering::new(vec![PhysicalSortExpr::new(key, asc())]).expect("non-empty");
        let merged = StreamingMergeBuilder::new()
            .with_sorted_spill_files(std::mem::take(&mut self.runs))
            .with_spill_manager(self.spill_manager.clone())
            .with_schema(Arc::clone(&self.spill_schema))
            .with_expressions(&ordering)
            .with_metrics(BaselineMetrics::new(&self.metrics, self.partition))
            .with_batch_size(self.batch_size)
            .with_reservation(self.merge_reservation.new_empty())
            .build()?;

        let mut state_ranges = Vec::with_capacity(self.aggr.len());
        let mut off = 1;
        for a in &self.aggr {
            let n = a.state_fields()?.len();
            state_ranges.push(off..off + n);
            off += n;
        }
        let merge = SortedMergeAggregate {
            input: merged,
            accs: make_accumulators(&self.aggr)?,
            state_ranges,
            keys: Vec::new(),
            groups: Vec::new(),
            schema: Arc::clone(&self.schema),
            batch_size: self.batch_size,
            done: false,
            _reservation: self.reservation,
        };
        let stream = futures::stream::try_unfold(merge, |mut m| async move {
            Ok(m.next_batch().await?.map(|b| (b, m)))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        )))
    }

    fn finish_in_memory(mut self) -> Result<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.schema);
        if self.table.len() == 0 {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                futures::stream::empty(),
            )));
        }
        let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(self.table.take_keys()))];
        self.table.reset();
        for acc in self.accs.iter_mut() {
            cols.push(acc.evaluate(EmitTo::All)?);
        }
        self.accs.clear();
        let batch = RecordBatch::try_new(Arc::clone(&schema), cols)?;
        let order = sort_to_indices(batch.column(0), Some(asc()), None)?;
        let chunks = take_chunks(&batch, &order, self.batch_size)?;
        drop(batch);
        // the output stays accounted until it has been consumed
        let reservation = self.reservation;
        reservation.resize(chunks.iter().map(|b| b.get_array_memory_size()).sum());
        let stream = futures::stream::iter(chunks).map(move |b| {
            let _keep = &reservation;
            Ok(b)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

/// Combines partial states arriving sorted by key (from merged spill runs).
struct SortedMergeAggregate {
    input: SendableRecordBatchStream,
    accs: Vec<Box<dyn GroupsAccumulator>>,
    state_ranges: Vec<std::ops::Range<usize>>,
    /// keys of the currently open groups (group index = position)
    keys: Vec<i64>,
    groups: Vec<usize>,
    schema: SchemaRef,
    batch_size: usize,
    done: bool,
    _reservation: MemoryReservation,
}

impl SortedMergeAggregate {
    async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if self.done {
                return Ok(None);
            }
            match self.input.next().await {
                Some(b) => {
                    self.merge(&b?)?;
                    // the last group may continue in the next batch: keep it open
                    if self.keys.len() > self.batch_size {
                        return self.emit(self.keys.len() - 1).map(Some);
                    }
                }
                None => {
                    self.done = true;
                    if self.keys.is_empty() {
                        return Ok(None);
                    }
                    return self.emit(self.keys.len()).map(Some);
                }
            }
        }
    }

    fn merge(&mut self, b: &RecordBatch) -> Result<()> {
        self.groups.clear();
        for &k in b.column(0).as_primitive::<Int64Type>().values() {
            if self.keys.last() != Some(&k) {
                self.keys.push(k);
            }
            self.groups.push(self.keys.len() - 1);
        }
        for (acc, range) in self.accs.iter_mut().zip(&self.state_ranges) {
            acc.merge_batch(&b.columns()[range.clone()], &self.groups, self.keys.len())?;
        }
        Ok(())
    }

    fn emit(&mut self, n: usize) -> Result<RecordBatch> {
        let emit_to = if n == self.keys.len() {
            EmitTo::All
        } else {
            EmitTo::First(n)
        };
        let keys: Vec<i64> = self.keys.drain(..n).collect();
        let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(keys))];
        for acc in self.accs.iter_mut() {
            cols.push(acc.evaluate(emit_to)?);
        }
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), cols)?)
    }
}

// ============================================================================
// Group table
// ============================================================================

/// Compact open-addressing `i64 → group index` table.
///
/// One 16-byte slot `(key, group)` per probe (vs. ctrl byte + `(group, hash)` entry +
/// `values[group]` in `GroupValuesPrimitive`), and the slots of a batch are prefetched
/// ahead of the dependent probes. `i64::MIN` is the empty-slot sentinel; that key is
/// tracked separately.
pub(crate) struct DenseKeyTable {
    slots: Vec<(i64, u32)>,
    mask: usize,
    bits: u32,
    keys: Vec<i64>,
    min_group: Option<u32>,
    hashes: Vec<usize>,
}

const EMPTY: i64 = i64::MIN;
const PREFETCH: usize = 16;

impl DenseKeyTable {
    pub(crate) fn with_capacity(groups: usize) -> Self {
        let cap = (groups.max(512) * 2).next_power_of_two();
        Self {
            slots: vec![(EMPTY, 0); cap],
            mask: cap - 1,
            bits: cap.trailing_zeros(),
            keys: Vec::new(),
            min_group: None,
            hashes: Vec::new(),
        }
    }

    #[inline(always)]
    fn slot_of(&self, k: i64) -> usize {
        // fibonacci hashing: the top bits are well mixed and independent of `hash % N`
        ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - self.bits)) as usize
    }

    #[inline(always)]
    fn prefetch(&self, i: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `i` is masked into the slot range; prefetch never faults anyway
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch(self.slots.as_ptr().add(i) as *const i8, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = i;
    }

    fn grow(&mut self) {
        let old = std::mem::take(&mut self.slots);
        let cap = old.len() * 2;
        self.slots = vec![(EMPTY, 0); cap];
        self.mask = cap - 1;
        self.bits = cap.trailing_zeros();
        for (k, g) in old.into_iter().filter(|(k, _)| *k != EMPTY) {
            let mut i = self.slot_of(k);
            while self.slots[i].0 != EMPTY {
                i = (i + 1) & self.mask;
            }
            self.slots[i] = (k, g);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// Bytes held by the table.
    pub(crate) fn size(&self) -> usize {
        self.slots.capacity() * size_of::<(i64, u32)>()
            + self.keys.capacity() * size_of::<i64>()
            + self.hashes.capacity() * size_of::<usize>()
    }

    /// Peak bytes while interning `extra` more keys: when the slot array has to grow,
    /// the old and the new array coexist during the rehash.
    pub(crate) fn peak_size_for(&self, extra: usize) -> usize {
        let mut cap = self.slots.len();
        while (self.keys.len() + extra) * 2 > cap {
            cap *= 2;
        }
        let keys = (self.keys.len() + extra).max(self.keys.capacity()) * size_of::<i64>();
        let slots = if cap == self.slots.len() {
            cap
        } else {
            cap + self.slots.len()
        } * size_of::<(i64, u32)>();
        slots + keys + extra.max(self.hashes.capacity()) * size_of::<usize>()
    }

    /// Drop all groups but keep the slot array (no regrowth churn after a spill).
    pub(crate) fn clear(&mut self) {
        self.slots.fill((EMPTY, 0));
        self.keys.clear();
        self.min_group = None;
    }

    /// Drop all groups and release memory.
    pub(crate) fn reset(&mut self) {
        *self = Self::with_capacity(0);
    }

    /// Group index for every key of `input`, assigning new indices as needed.
    pub(crate) fn intern(&mut self, input: &[i64], groups: &mut Vec<usize>) {
        groups.clear();
        groups.reserve(input.len());
        while (self.keys.len() + input.len()) * 2 > self.slots.len() {
            self.grow();
        }
        let mut hashes = std::mem::take(&mut self.hashes);
        hashes.clear();
        hashes.extend(input.iter().map(|&k| self.slot_of(k)));
        for &h in hashes.iter().take(PREFETCH) {
            self.prefetch(h);
        }
        for (r, &k) in input.iter().enumerate() {
            if let Some(&h) = hashes.get(r + PREFETCH) {
                self.prefetch(h);
            }
            if k == EMPTY {
                let g = match self.min_group {
                    Some(g) => g as usize,
                    None => {
                        let g = self.keys.len();
                        self.keys.push(k);
                        self.min_group = Some(g as u32);
                        g
                    }
                };
                groups.push(g);
                continue;
            }
            let mut i = hashes[r];
            let g = loop {
                // SAFETY: `i` is always masked into `0..slots.len()`
                let (sk, sg) = unsafe { *self.slots.get_unchecked(i) };
                if sk == k {
                    break sg as usize;
                }
                if sk == EMPTY {
                    let g = self.keys.len();
                    self.slots[i] = (k, g as u32);
                    self.keys.push(k);
                    break g;
                }
                i = (i + 1) & self.mask;
            };
            groups.push(g);
        }
        self.hashes = hashes;
    }

    /// Keys in group-index order; the table must be `reset` before reuse.
    pub(crate) fn take_keys(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.keys)
    }
}

// ============================================================================
// DataFrame integration
// ============================================================================

/// `TableProvider` exposing an [`EdgeAggregateExec`] to the DataFrame API. Every scan
/// gets a fresh operator instance, so the resulting `DataFrame` can be planned and
/// executed more than once.
#[derive(Debug)]
pub(crate) struct EdgeAggregateTable(Arc<EdgeAggregateExec>);

impl EdgeAggregateTable {
    pub(crate) fn new(exec: EdgeAggregateExec) -> Self {
        Self(Arc::new(exec))
    }
}

#[async_trait::async_trait]
impl TableProvider for EdgeAggregateTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.0.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(self.0.fresh()?);
        let all: Vec<usize> = (0..self.0.schema.fields().len()).collect();
        match projection {
            Some(p) if *p != all => {
                let exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = p
                    .iter()
                    .map(|&i| {
                        let name = self.0.schema.field(i).name().clone();
                        (Arc::new(Column::new(&name, i)) as _, name)
                    })
                    .collect();
                Ok(Arc::new(ProjectionExec::try_new(exprs, plan)?))
            }
            _ => Ok(plan),
        }
    }
}

/// A Pregel aggregate expression split into the aggregate functions the operator runs
/// and the projection that finishes it (e.g. `most_common(array_agg(msg))` becomes
/// `array_agg(msg) AS __ea_agg_0` + `most_common(__ea_agg_0) AS <alias>`).
pub(crate) struct LoweredMessageAggregates {
    aggregates: Vec<Expr>,
    post: Vec<Expr>,
}

const EA_AGG_PREFIX: &str = "__ea_agg_";

/// Split user aggregate expressions; `None` if they contain no aggregate function.
pub(crate) fn split_aggregates(exprs: &[Expr]) -> Result<Option<LoweredMessageAggregates>> {
    if exprs.is_empty() {
        return Ok(None); // messages are not aggregated at all
    }
    let mut aggregates = Vec::new();
    let mut post = Vec::with_capacity(exprs.len());
    for e in exprs {
        let before = aggregates.len();
        let rewritten = e
            .clone()
            .transform_up(|node| match node {
                Expr::AggregateFunction(_) => {
                    let name = format!("{EA_AGG_PREFIX}{}", aggregates.len());
                    aggregates.push(node.alias(&name));
                    Ok(Transformed::yes(col(LogicalColumn::new_unqualified(name))))
                }
                other => Ok(Transformed::no(other)),
            })?
            .data;
        if aggregates.len() == before {
            return Ok(None); // not an aggregate (e.g. a constant): use the generic path
        }
        post.push(rewritten);
    }
    Ok(Some(LoweredMessageAggregates { aggregates, post }))
}

impl LoweredMessageAggregates {
    /// Build `EdgeAggregateExec(state, edges)` + the finishing projection as a DataFrame
    /// with columns `[key, <aggregate aliases>...]`. Returns `None` when an aggregate is
    /// not supported by the operator (`FILTER`, `ORDER BY` inside the aggregate).
    pub(crate) async fn build(
        &self,
        ctx: &SessionContext,
        state: DataFrame,
        edges: DataFrame,
    ) -> Result<Option<DataFrame>> {
        let key = state.schema().field(0).name().clone();
        let state_plan = state.clone().create_physical_plan().await?;
        let edges_plan = edges.create_physical_plan().await?;

        // Analyze a logical `Aggregate` over the same input so the aggregates get exactly
        // the type coercion the regular plan would apply (e.g. `sum(Int32)` → Int64).
        let session = ctx.state();
        let analyzed = session.analyzer().execute_and_check(
            state
                .clone()
                .aggregate(
                    vec![col(LogicalColumn::new_unqualified(&key))],
                    self.aggregates.clone(),
                )?
                .into_unoptimized_plan(),
            session.config_options(),
            |_, _| {},
        )?;
        let LogicalPlan::Aggregate(agg) = analyzed else {
            return Err(DataFusionError::Internal(
                "EdgeAggregateExec: expected an Aggregate plan".into(),
            ));
        };
        let logical: &DFSchema = agg.input.schema();
        let physical = state_plan.schema();
        if logical.fields().len() != physical.fields().len() {
            return Ok(None); // the analyzer changed the input: stay on the generic path
        }
        let planning = PhysicalPlanningContext::default();
        let mut aggr = Vec::with_capacity(agg.aggr_expr.len());
        for a in &agg.aggr_expr {
            let lowered = LoweredAggregateBuilder::new(
                a,
                logical,
                &physical,
                session.execution_props(),
                &planning,
            )
            .build()?;
            if lowered.filter.is_some() || !lowered.order_bys.is_empty() {
                return Ok(None);
            }
            aggr.push(lowered.aggregate);
        }
        let exec = EdgeAggregateExec::try_new(state_plan, edges_plan, aggr)?;
        let mut select = vec![col(LogicalColumn::new_unqualified(key))];
        select.extend(self.post.iter().cloned());
        Ok(Some(
            ctx.read_table(Arc::new(EdgeAggregateTable::new(exec)))?
                .select(select)?,
        ))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bench;
