# Context-parallel ICL fit attention

For FP32 inference without autocast, `ContextParallelKumoTabular` fits ICL using MATH scaled dot-product attention over the full local query shard and temporary gathered global K/V. This selects the existing gathered-SDPA path by setting the fit query extent to the local row count and the key extent to the complete context row count. Other dtypes and autocast retain their existing attention settings. Prediction retains the configured tiled/reduction path.

The last ICL fit layer only records K/V and has no attention queries. Every other layer processes each rank's local queries against context K/V assembled in group-rank order. Temporary global K/V never enters the persistent cache: each rank still records and offloads its own cache shard.

## Memory tradeoff

Full-query MATH SDPA can require substantially more temporary GPU memory than tiled attention. For `N` context rows, `P` balanced ranks and `H` attention heads, one FP32 score matrix per estimator has approximately `4 * H * ceil(N / P) * N` bytes. Additional intermediates, model state and cache coexist with this matrix. Temporary gathered K/V adds storage proportional to the global context length on every rank.

At 10,000 context rows, 16 heads and eight ranks, one such score matrix is approximately 0.8 GB per rank. This is a workspace estimate, not a model peak-memory bound. The quadratic dependence on context length means these measurements do not establish larger-context or weak-scaling capacity. A full local query shard is deliberate here; query/key chunk settings still govern prediction.

## Validation scope

H100 experiments used a benchmark-only implementation of the same full-query/gathered-K/V computation: a complete fit and prediction warmup, five genuinely different contexts with fixed held-out queries, fresh-model references, and two reversed clean sequences. Reported fit time takes the maximum rank per fit and averages positions 2–4 across the sequences. Synthetic and real-data experiments passed unchanged-tolerance comparisons against their previous context-parallel baselines. Some strict comparisons to native single-GPU predictions still fail; zero class disagreements do not establish native numerical equivalence.

The integrated implementation reuses the existing distributed attention primitive. Local CPU tests check actual full-query SDPA operands, native ICL cache slices, empty and uneven owners, changed contexts, and first/repeat prediction on one and two ranks. Existing attention, model and sharded-cache tests cover additional layouts through eight CPU ranks. These CPU tests do not establish CUDA scheduling or the exact integrated source's GPU performance.

MATH selection here controls ordinary fit SDPA calls. Existing column-summary attention invokes an efficient operator directly and is outside that selector. This change does not newly enable the separately researched static all-gather schedule or efficient ICL backend.
