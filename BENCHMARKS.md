# Benchmarks

Reproducible comparisons of Einops with equivalent, handwritten Nx operations.
This baseline uses `Nx.BinaryBackend`, `Nx.Defn.Evaluator`, and float32 tensors.
It measures the existing implementation without changing library code.

## Run

Use the versions selected by `mise.toml`, from the repository root:

```sh
mise exec -- mix deps.get --check-locked
mise exec -- mix run bench/run.exs --check
mise exec -- mix run bench/run.exs
```

Run in the default `dev` environment; Benchee is a development dependency.
The report writer uses Elixir's built-in JSON encoder (Elixir 1.18+); the pinned
toolchain is Elixir 1.20.5. This does not change the library's minimum version.
`--check` validates every workload without collecting timings or writing files.
CI runs this command alongside the existing tests and documentation checks.
There are no performance thresholds in CI.

A measured run writes `results.csv` and `environment.json` under `bench/output/`,
which is ignored by Git. Existing results are preserved; select a new directory
for another run:

```sh
mise exec -- mix run bench/run.exs --output bench/output/second-run
```

The requested durations are one second of warmup, three seconds of timing, and
one second of memory measurement per scenario, with one worker. A collection
can finish early at the 1,000,000-sample cap. A full run takes several minutes.
Durations can be changed explicitly:

```sh
mise exec -- mix run bench/run.exs --warmup 2 --time 5 --memory-time 1 --output bench/output/longer-run
```

## Workloads

| Case | Einops pattern | Direct Nx equivalent |
|---|---|---|
| `reshape` | `b t c -> b (t c)` | Reshape |
| `split_heads` | `b t (h d) -> b h t d`, `h: 4` | Reshape, then transpose |
| `permute_merge` | `b t c -> t (b c)` | Transpose, then reshape |
| `repeat` | `b t c -> b t (c copies)`, `copies: 2` | Reshape, broadcast, reshape |
| `mean` | `b t c -> b c`, `:mean` | Mean over axis 1 |
| `parse_shape` | `b ... c` | Read `Nx.shape` and construct the same map |

| Size | Input shape | Input elements | Input payload |
|---|---|---:|---:|
| Small | `{2, 8, 16}` | 256 | 1 KiB |
| Medium | `{8, 64, 128}` | 65,536 | 256 KiB |
| Large | `{16, 128, 512}` | 1,048,576 | 4 MiB |

The repeat case doubles the output element count. Metadata cases use templates
with the same shapes, so they allocate no input tensor payload.

## What is measured

The harness contains **86 scenarios**:

- **Eager execution:** five tensor cases, three sizes, two implementations.
- **Precompiled execution:** the same comparisons, using functions compiled
  once from templates before timing.
- **Compilation:** the five medium cases for both implementations. Each call
  traces the function and prepares an Evaluator graph; it does not execute it.
- **Parsing and parsing plus planning:** the five medium patterns through
  the internal parser and transformation planner.
- **Shape metadata:** `parse_shape` and its direct equivalent at all three sizes.

Parsing includes syntax/rank validation and ellipsis expansion. Planning
includes parsing, shape inference, and plan construction. These are nested
measurements, not independent components to add or subtract. They call internal
modules solely for diagnostics, without adding a public API.

Nx's Evaluator invokes compilation on each `jit` call. Execution-only scenarios
therefore use `Nx.Defn.compile/3` before timing and repeatedly call the returned
function. These results concern Evaluator graph execution; EXLA, Torchx, native
kernel optimization, and GPU performance are not measured.

Inputs are deterministic, nonuniform, unnamed, and unvectorized. Each tensor
case checks exact shape, dtype, ordinary names, vectorized-axis metadata, and
BinaryBackend output.
Reshape/repeat values must match exactly; means use `atol = rtol = 1e-5`.
Both compiled implementations are checked again with changed input values to
detect accidentally captured tensor constants. Metadata maps must match exactly.
Input construction, compilation for execution-only jobs, correctness checks,
binary conversion, and report writing are outside the timed functions.

## Reading the results

`results.csv` records means, medians, p99, standard deviations, sample counts,
and heap allocation statistics. Time columns are **nanoseconds**; memory columns
are **bytes**. Empty memory cells mean no memory samples were collected.
Compare implementations only within the same case, size, and phase.
Benchee can print console memory multipliers across unrelated jobs even with
comparison output disabled; use the matched CSV rows for comparisons.

Benchee measures **BEAM process heap allocations**, not peak memory or total
tensor storage. Large BinaryBackend payloads live in off-heap binaries and are
not included in that number. Host memory displayed by Benchee can also exceed
the container's limit; `environment.json` records the cgroup limits when present.

The environment record includes runtime/library versions, machine information,
active schedulers, configuration, timestamps, Git revision, and source hashes.
An uncommitted harness is recorded as a dirty working tree; the file hashes
identify the measured code. Raw iteration samples are not retained.

Keep measured results as snapshots. Shared-runner noise, scheduling, garbage
collection, small sample counts, and timer overhead can affect results. Review
the standard deviation and sample count before interpreting small differences.
Repeat measurements on the target machine before drawing performance conclusions.

## Recorded baseline

Measured on **2026-12-10 (KST)** on a shared Linux runner with an Intel Xeon
Platinum 8573C, four active BEAM schedulers, and 9.73 GB reported memory.
Elixir 1.20.5, OTP 29.1.3, Nx 1.0.0, and Benchee 1.5.1 were used with the
default durations above. The container did not expose cgroup limit files.

The library revision was `b8f42133ca7736ce7eea810f56201ba1f456e369` (v0.1.0).
The new harness was uncommitted during measurement; its exact hash and the
library/dependency hashes are retained with the results.

Snapshot: [CSV statistics](https://github.com/woncoh1/einops-nx/blob/main/bench/results/2026-12-10-binary-backend/results.csv)
and [environment record](https://github.com/woncoh1/einops-nx/blob/main/bench/results/2026-12-10-binary-backend/environment.json).

Observed **median latency in microseconds** for the medium input:

| Case | Einops eager | Nx eager | Einops precompiled | Nx precompiled |
|---|---:|---:|---:|---:|
| `reshape` | 23.379 | 0.219 | 0.505 | 0.503 |
| `split_heads` | 183.896 | 138.083 | 118.174 | 114.065 |
| `permute_merge` | 54.068 | 27.648 | 28.582 | 28.154 |
| `repeat` | 11,565.253 | 11,302.606 | 11,352.272 | 11,206.516 |
| `mean` | 11,592.663 | 10,918.727 | 10,779.044 | 11,057.656 |

What this run supports:

- **Eager pattern work is a clear optimization target.** Medium reshape took
  23.379 µs versus 0.219 µs for direct Nx. Its parsing-plus-planning median was
  22.408 µs. This is consistent with substantial host-side overhead for cheap
  tensor operations; it is not a subtraction-based cost decomposition.
- **Precompiled medians were close to direct Nx in these cases.** Medium
  reshape measured 0.505 versus 0.503 µs. The other medium ratios ranged from
  about 0.975 to 1.036. These are observations from one run, not equivalence
  guarantees or evidence of a small speedup.
- **The heap figures show the same distinction.** Medium reshape allocated
  10,000 versus 344 bytes per eager call, while both precompiled paths allocated
  1,184 bytes. These figures exclude off-heap tensor payloads.

Treat the large repeat results as preliminary: they contain only **4–5 timing
samples and 2 allocation samples** per scenario. The full CSV retains every
case, including these low-sample results. Very fast native jobs also showed
large timing outliers, with standard deviations exceeding their means by
orders of magnitude. No claim of an Einops speedup or a stable few-percent
difference follows from this run.

Parsing and planning were measured separately in time. For example, repeat
parsing had a higher median than parsing-plus-planning in this noisy run.
This reinforces why these independently sampled, nested measurements must
not be added or subtracted to infer exact component costs.

## Primary references

- [Benchee 1.5.1 configuration](https://benchee.hexdocs.pm/1.5.1/Benchee.Configuration.html)
- [Benchee memory collector](https://github.com/bencheeorg/benchee/blob/1.5.1/lib/benchee/benchmark/collect/memory.ex)
- [Nx 1.0 compilation](https://nx.hexdocs.pm/1.0.0/Nx.Defn.html#compile/3)
- [Nx 1.0 Evaluator](https://github.com/elixir-nx/nx/blob/v1.0.0/nx/lib/nx/defn/evaluator.ex)
- [Erlang binary handling](https://www.erlang.org/doc/system/binaryhandling.html)
