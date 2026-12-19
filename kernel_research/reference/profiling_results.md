# AutoRound GPU profile on RTX 5090

The four PyTorch traces in `profiling/traces/intel-autoround-20261215T220753Z/`
contain 44,022 CUDA kernel launches. [The manifest](expected_kernels.json)
stores per-trace totals, launch signatures and per-operation medians.
[Kernel identification](kernel_identification.md) maps the IDs to source
and model layers.

## Time by phase

Each cell gives **summed GPU milliseconds** and the percentage of that column.
Prefill covers a **whole prompt**. Decode covers **one generated token**,
averaged over 25 steps. Multiply the decode column by the number of decode
steps before comparing it with prefill for a workload.

| GPU operation | Prefill 4K | Prefill 100K | Decode 4K | Decode 100K |
|---|---:|---:|---:|---:|
| K1 Marlin | 287.38 (89.39%) | 7,025.56 (59.96%) | — | — |
| K2 Marlin B/A | 0.58 (0.18%) | 14.22 (0.12%) | — | — |
| K3 Marlin | — | — | 2.972 (55.32%) | 2.967 (39.67%) |
| K4 Marlin B/A | — | — | 0.487 (9.06%) | 0.486 (6.50%) |
| K5 FlashInfer including final chunk | 8.17 (2.54%) | 4,059.15 (34.65%) | — | — |
| K6 FlashInfer attention | — | — | 0.149 (2.77%) | 2.135 (28.55%) |
| K6 merge | — | — | 0.025 (0.46%) | 0.044 (0.59%) |
| K7 BF16 LM head | 1.30 (0.40%) | 32.48 (0.28%) | 1.286 (23.93%) | 1.284 (17.17%) |
| Remaining kernels | 24.05 (7.48%) | 584.85 (4.99%) | 0.454 (8.45%) | 0.562 (7.51%) |
| **Sum** | **321.49** | **11,716.26** | **5.373** | **7.478** |

For the earlier family-level breakdown, add K1 + K2 or K3 + K4 for
Marlin. The earlier FlashInfer decode figure counted the attention kernel
alone. Its merge was part of the remainder. The isolated K6 baseline
includes both launches because both are needed for the output.

**Overlapping kernels count twice in the sums.** For example, K3 and K4
together sum to 3.459 ms at 4K and 3.453 ms at 100K per decode step. Taking
the union of their time intervals gives about 2.978 and 2.973 ms respectively.
K4 runs almost entirely in parallel with K3. Use the
[server measurements](../../benchmarks/RESULTS.md) for user-visible latency.
Cold time to first token was 0.342 s at 4K and 11.908 s at 100K. Median
inter-token latency was 4.832 ms and 6.907 ms respectively.

## Expected duration of one isolated operation

These are **trace medians in microseconds**. Each sample sums the launches
belonging to a single invocation. The runner compares a separate CUDA-event
median to these values. Use `python kernel_research/run_baselines.py --list`
from the repository root for all 43 cases.

| Case | What runs once | CUDA launches | Median µs |
|---|---|---:|---:|
| `K1-4096x4096x24576` | MLP gate/up, full chunk | 4 | 4,191.54 |
| `K1-1792x4096x24576` | MLP gate/up, padded tail | 2 | 1,833.77 |
| `K1-4096x12288x4096` | MLP down, full chunk | 1 | 2,056.99 |
| `K3-1x4096x24576` | MLP gate/up, one token | 1 | 37.82 |
| `K3-1x12288x4096` | MLP down, one token | 1 | 23.01 |
| `K5-4096` | 4,096 queries, 4,096 keys | 1 | 1,024.96 |
| `K5-98304` | 4,096 queries, 98,304 keys | 1 | 39,983.64 |
| `K5-100000` | 1,696 queries, 100,000 keys | 1 | 18,365.60 |
| `K6-4097` | Decode attention + merge after 4K | 2 | 21.70 |
| `K6-100001` | Decode attention + merge after 100K | 2 | 272.42 |
| `K7-head` | Last hidden state to vocabulary logits | 1 | 1,286.01 |

K5-100000 is faster than K5-98304 because the last chunk contains fewer
queries. K6 has eight invocations per generated token, one in each full
attention layer. The two K6 medians pool all 25 nearby lengths for each
prompt. A similar timing alone cannot establish that the same kernel ran.

## Where the time goes

- **Prefill.** K1 dominates both lengths. In the 100K run, the MLP gate/up
  and down projections together account for about 4.89 s of K1's 7.03 s.
  K5 grows with the length of the visible prefix and reaches 4.06 s.
- **Decode.** K3 and K7 cost almost the same at both lengths. K6 including
  its merge accounts for about 95% of the increase in summed kernel time
  from 4K to 100K. Its contribution depends strongly on context length.

These measurements identify where to compare custom implementations. Any
end-to-end speedup still needs a server benchmark with the same workload.
