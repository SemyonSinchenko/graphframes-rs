# graphframes-rs

An experimental single node out-of core graph algorithms.

## About

The project aims to re-implement the GraphX computation model ([_Gonzalez, J. E., Xin, R. S., Dave, A., Crankshaw, D., Franklin, M. J., & Stoica, I. (2014). {GraphX}: Graph processing in a distributed dataflow framework. In 11th USENIX symposium on operating systems design and implementation (OSDI 14) (pp. 599-613)._](https://www.usenix.org/system/files/conference/osdi14/osdi14-paper-gonzalez.pdf)) inside the [Apache DataFusion](https://datafusion.apache.org/).

The main idea behind this tool is the question why one should move the data outside the query engine, convert it to Compressed Sparse Rows and then transform it back just to run one of graph algorithms as part of the broader data processing pipeline. And the answer is simple: one doesn't need to do so.

Graph is threated as two relations:

- `edges`
- `vertices`

and algorithms are implemented as relational operations like `SELECT`, `JOIN`, `GROUP BY` and `AGGREGATE` over this two relations.

The "driver" is stateless and does not handle any data bigger a few constants. All the algorithms are written in the way when the peak memory consumption does not depend of the data size but depend only on DataFusion's batch-size and an amount of parallel workers.

## State of the project

Right now there is a CLI that can be used but I cannot guarantee that there won't be any breaking changes in the future. No releases or published artifacts for now. While the libraray public surface is stabilizing, I cannot guarantee as well there won't be any breaking changes.

Feel free to open an issue if you have an idea of what can be chnaged and how the public API should look like.

Python bindings with `pyo3` / `maturin` are planned but out-of-scope right now.

Right now the project is able to run *some* graph algorithms on billion-scale graphs on a sinlge node. See current benchmark results [here](benches/results/README.md).

## Usage

### CLI

#### Installation

```sh
cargo install --git https://github.com/SemyonSinchenko/graphframes-rs
```

This builds and installs the `graphframes` binary. The CLI is part of the default feature set, so no extra flags are required.

#### CLI

The binary takes an algorithm as a subcommand, reads a graph from a vertices file and an edges file, and writes the result as parquet to an output directory.

```sh
graphframes page-rank \
  --vertices vertices.parquet \
  --edges edges.parquet \
  --output file:///tmp/pagerank/ \
  --tol 0.01
```

Vertices must contain an Int64 `id` column; edges must contain Int64 `src` and `dst` columns. If your input uses different names, map them with `--id-col-name`, `--src-col-name`, and `--dst-col-name`. The input format defaults to parquet; `--format csv` and `--format json` are also available.

String keys are also accepted: if `id`/`src`/`dst` are string columns, the CLI remaps them to synthetic Int64 ids (Spark's `monotonically_increasing_id`-style partition stamping via `from_string_ids`) and keeps the original values in an `origin_id` column of the vertices output.

Two input-adjacent flags exist: `--symmetrize` adds the reverse of every edge
after loading (for algorithms defined on undirected graphs whose input stores
each edge only once, e.g. LDBC undirected datasets — note that PageRank is
only defined on directed graphs, so symmetrizing is a per-algorithm decision
for the caller), and `--weighted` keeps the edge weight column (`--weight-col-name`,
default `weight`) in the graph. No algorithm consumes weights yet, but keeping
the column makes the loaded graph ready for the upcoming weighted algorithms
(e.g. SSSP).

Available algorithms:

- `page-rank`: PageRank centrality;
- `wcc`: Weakly Connected Components;
- `mis`: Maximal Independent Set;
- `kcore`: K-Core decomposition;
- `hyperanf`: Approximate Neighbor Function;
- `shortest-path`: Multi-Source Shortest Path;
- `classical-lp`: Classical (Raghavan) Label Propagaion;
- `pic`: Power Iteration Clustering;
- `fastrp`: FastRP (Fast Random Projection) vertex embeddings (optional per-iteration L1/L2 degree normalization, optional weighted linear combination of the iterates `H = Σ w_t·H_t`, and optional L2 output normalization);
- `fastrp-clustering`: graph clustering over FastRP embeddings (unit norm) + K-Means;
- `mllib kmeans`: raw K-Means over a `List<Float32>` feature column of the vertices file (no edges read).

Each has its own arguments — run `graphframes <algorithm> --help` for the full list. For what each algorithm computes, see [References](#references).

#### Tuning

This project is designed to be out-of-core and rely on DataFusion spilling during joins and manually offloading to disk intermediate stages. Three knobs trade off memory, parallelism, and disk usage. Each can be set on the command line **or** via an environment variable; the flag takes precedence over the env var, which takes precedence over the default.

**a) Memory pool** — `--max-memory` (env `GRAPHFRAMES_MAX_MEMORY`, default `4G`).

Size of the DataFusion's spill pool ([`FairSpillPool`](https://docs.rs/datafusion/latest/datafusion/execution/memory_pool/struct.FairSpillPool.html)). Operators that exceed their share of the pool spill intermediate data to disk instead of failing with an out-of-memory error. A larger value reduces spilling at the cost of RAM.

**b) Parallelism** — `--num-workers` (env `GRAPHFRAMES_NUM_WORKERS`, default `2`).

Maps to DataFusion's `target_partitions`: the number of partitions the engine processes concurrently.

**c) The trade-off.**

The spill pool is shared fairly among the operators running at the same time. Raising `--num-workers` runs more partitions concurrently, which tends to increase the number of concurrent memory consumers and so shrinks the fair share each one gets. More workers means more parallelism but more spilling (and slower work per partition); fewer workers means more memory per consumer but less parallelism. There is no universally correct value — measure on your own graph and hardware. Defaults are ~fine for something less than 500M of edges.

**d) Input / output.**

Input format is parquet by default; `--format csv` and `--format json` are supported and follow DataFusion's default schema inference and parsing. Output is always parquet, written to a `file://` directory; the directory is created if it does not exist.

**e) Checkpoint / spill directory** — `--checkpoint-dir` (env `GRAPHFRAMES_WORKDIR`, default `gf_workdir`).

The work directory holds two kinds of data: the algorithms' parquet checkpoints (written and re-read between iterations) and DataFusion's spill files. Both are high-throughput and latency-sensitive, and on large graphs the algorithms can stream large amounts of data through them. On my experiments during processing billion-scale graphs with limited memory (~5-6GB limit) the process read from disk more than 200GBs. Point this at the fastest local storage available, preferably a dedicated NVMe or SSD. Network filesystems and spinning disks will make spill and checkpoint latency dominate runtime. The directory is created if missing; relative paths resolve against the current directory. `--max-temp-file` (env `GRAPHFRAMES_MAX_TEMP_FILE`, default `200G`) bounds the total size of the spill subdirectory. For graphs of the size of few billions edges and vertices the default may be not enough.

**f) Fused Pregel message step** — env `GRAPHFRAMES_EDGE_AGGREGATE` (`true`/`false`, default `true`; library: `graphframes.edge_aggregate` in `GraphFramesConfig`).

When a Pregel step sends a single source-to-destination message computed from the source state only (PageRank, CDLP, k-core and HyperANF all do), it runs as one fused operator, `EdgeAggregateExec`: a streaming merge join of the sorted state and edge checkpoints by `src`, followed by a group-by on `dst`. This replaces the join, the shuffle of every message and the hash aggregation, and removes the checkpoint of the aggregated messages. Its output is already partitioned and sorted like the vertex state, so the update join needs neither a shuffle nor a sort. It takes part in the memory pool and spills its partial aggregates to sorted runs under memory pressure. Set the variable to `false` to fall back to the generic join + aggregate plan.

### Library

TBD

## Known Limitations

- Some algorithms (K-Core, Label Propagation, etc.) are implemented with an assumption that the single node degree in the graph is always less than `i32::MAX`. In other words it is assummed that each node has less than ~2 billions neighbors / adjacent edges. While it is possible to support graph with hubs with more than 2B neighbors it will introduce a performance degradation for anything less (99.999% of all the graphs in the world). If you are working with a graph where a hub has degree gretater than 2B I would recommend to take a look on edges prunning technique if you want to use this library.

## References

### Core

- **Pregel**:
  - _Malewicz, Grzegorz, et al. "Pregel: a system for large-scale graph processing." Proceedings of the 2010 ACM SIGMOD International Conference on Management of data. 2010._
  - _Gonzalez, Joseph E., et al. "{GraphX}: Graph processing in a distributed dataflow framework." 11th USENIX symposium on operating systems design and implementation (OSDI 14). 2014._

### Centrality Metrics

- **PageRank**: _Zadeh, R., et al. "Cme 323: Distributed algorithms and optimization, spring 2015." University Lecture (2015)._
- **K-Core**: _Mandal, Aritra, and Mohammad Al Hasan. "A distributed k-core decomposition algorithm on spark." 2017 IEEE International Conference on Big Data (Big Data). IEEE, 2017._
- **Approximate Neighbor Function**: _Boldi, Paolo, Marco Rosa, and Sebastiano Vigna. "HyperANF: Approximating the neighbourhood function of very large graphs on a budget." Proceedings of the 20th international conference on World Wide Web. 2011._

### Connectivity

- **Multi Source Shortest Paths**: _Malewicz, Grzegorz, et al. "Pregel: a system for large-scale graph processing." Proceedings of the 2010 ACM SIGMOD International Conference on Management of data. 2010._
- **Weakly Connected Components**: _Bögeholz, Harald, Michael Brand, and Radu-Alexandru Todor. "In-database connected component analysis." 2020 IEEE 36th International Conference on Data Engineering (ICDE). IEEE, 2020._

### Community Detection

- **Classical Label Propagation**: _Raghavan, Usha Nandini, Réka Albert, and Soundar Kumara. "Near linear time algorithm to detect community structures in large-scale networks." Physical Review E—Statistical, Nonlinear, and Soft Matter Physics 76.3 (2007): 036106._
- **Power Iteration Clustering**: _Lin, Frank, and William W. Cohen. "Power iteration clustering." (2010)._

### Subgraphs

- **Maximal Independent Set**: _Ghaffari, Mohsen. "An improved distributed algorithm for maximal independent set." Proceedings of the twenty-seventh annual ACM-SIAM symposium on Discrete algorithms. Society for Industrial and Applied Mathematics, 2016._

### Embeddings

- **FastRP**: _Chen, Haochen, et al. "Fast and accurate network embeddings via very sparse random projection." Proceedings of the 28th ACM international conference on information and knowledge management. 2019._
