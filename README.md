# Apple Neural Engine benchmarks

This COMP 554 project measures how throughput on the Apple M5 Neural Engine changes as a workload grows. The [published M4 results](https://maderix.github.io/articles/inside-the-m4-ane-part-2/) provide context. Our square workload uses a 1×1 convolution to perform the same math as square matrix multiplication. Comparing chip generations directly requires running the same implementation on both chips.

## Tests

| Test | Purpose |
| --- | --- |
| `upstream-smoke` | Check that the original benchmark runs. It fixes the spatial dimension at 64 and varies the channel count. The size column reports weights alone, in MiB. |
| `square` | Check a small case against a CPU reference, then sweep seven square sizes. Each size gets five warm-up evaluations and 100 timed evaluations after compilation and loading. |
| `square ascending` / `square descending` | Run sizes 2048 and 2176 in opposite orders to check whether the slowdown depends on which runs first. |

The square test reports median latency and computes throughput from the operation count and that latency. Its working-set estimate counts three FP16 matrices (`6 × N²` bytes). The archived logs under `results/preliminary/` predate the balanced-order check. The smoke-test log comes from the upstream code, before the weight-header correction in the square test.

## Final report data

The [November 28 M5 run log](results/final/m5-final-20261128-222219.txt) contains the smoke test, three full sweeps, and six execution-order checks used in the final report.

## Run locally

Use Terminal on an Apple silicon Mac with Xcode Command Line Tools. The benchmark uses private ANE APIs, so compatibility depends on the chip and macOS version. The build needs no third-party libraries.

```sh
make
./build/upstream-smoke
./build/square
```

To collect an order-controlled run, close active background workloads and record the chip and macOS version with the results.

```sh
mkdir -p results/local
log="results/local/paired-$(date +%Y%m%d-%H%M%S).txt"
(
  set -e
  sw_vers
  system_profiler SPHardwareDataType | awk '/Chip:/ { print }'
  for run in 1 2 3; do
    for order in ascending descending; do
      printf '\nPair %s, %s\n' "$run" "$order"
      ./build/square "$order"
    done
  done
) > "$log" 2>&1
cat "$log"
```

The benchmark sources derive from [maderix/ANE at d91c984](https://github.com/maderix/ANE/tree/d91c9845c0784dec7753048954fc6d0e8411fe29), distributed under the MIT license.
