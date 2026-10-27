# Notes: host-selection telemetry in the baseline (2026-10-27)

Read from `baseline.csv`. Medians per C1 run (a and b), in ms; 30 timed repetitions each.

## Where the 8-bit pipeline spends its time (`two_stage`, N = 10^6)

| W | run | kernel1 | d2h | select | gather | h2d2 | rescore | d2h2 | total |
|---|---|---|---|---|---|---|---|---|---|
| 12 | a | 0.822 | 0.088 | 10.203 | 0.004 | 0.015 | 0.008 | 0.011 | 11.169 |
| 12 | b | 0.822 | 0.093 | 10.194 | 0.004 | 0.015 | 0.008 | 0.011 | 11.164 |
| 38 | a | 0.822 | 0.088 | 10.221 | 0.015 | 0.020 | 0.008 | 0.010 | 11.201 |
| 38 | b | 0.826 | 0.095 | **25.610** | 0.032 | 0.025 | 0.013 | 0.013 | **26.624** |
| 101 | a | 0.822 | 0.088 | 10.208 | 0.039 | 0.031 | 0.009 | 0.010 | 11.226 |
| 101 | b | 0.822 | 0.091 | 10.199 | 0.039 | 0.031 | 0.008 | 0.011 | 11.217 |
| 1,000 | a | 0.823 | 0.088 | 10.252 | 0.453 | 0.132 | 0.010 | 0.010 | 11.792 |
| 10,000 | a | 0.825 | 0.085 | 10.683 | 6.122 | 1.133 | 0.030 | 0.016 | 18.916 |
| 100,000 | a | 0.825 | 0.086 | 10.079 | 60.27 | 11.106 | 0.203 | 0.023 | 82.613 |
| 100,000 | b | 0.832 | 0.093 | **24.083** | **128.6** | 11.119 | 0.212 | 0.027 | **165.083** |

At 3×10^6 (W = 12, 38, 101) both runs agree: select 19.6 to 19.7 ms of a 22.4 to 22.5 ms total.

## What it says

- **Selection handling dominates.** At 10^6 and W = 101: d2h + select + gather + h2d2 = 10.37 ms of
  11.22 (92%). The 8-bit scan kernel is 0.822 ms.
- **The host side varies between runs; the GPU side does not.** In run b, at W = 38 and W = 100,000,
  the host selection took 2.4 to 2.5 times as long as in run a (25.6 against 10.2 ms; within run b
  the spread is small, 25.4 to 31.7 ms), and at W = 100,000 the host gather (a `memcpy` of rows into
  pinned staging) doubled too. Same binary, same data, same node, same job. The kernels and copies
  on the GPU side agree to within a few percent. Both host steps that slowed are memory-bound loops
  over host memory, which points at the host's memory state (placement, bandwidth, frequency) during
  those configurations. Not investigated further. The pooled median of the two runs at W = 38
  (17.8 ms) describes neither run; the project's rule is to analyse each run on its own.
- **Why it matters for the experiment.** Moving selection onto the GPU removes both the 10 ms and the
  host-side variance: the selection would read 4 MB on the device instead of walking an index array
  of 10^6 entries in host memory.
