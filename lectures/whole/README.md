# Whole lectures, as used

Every lecture in [lecture-jax](https://github.com/QuantEcon/lecture-jax), run as written in one fresh process each, timed cell by cell, on four of QuantEcon's devices and on the T4 runner that the lectures' CI uses. This is the first part of [#4](https://github.com/QuantEcon/benchmarks/issues/4): which lectures run faster on a CPU than on the GPU they are built on, and where each lecture's time goes.

The second part, lecture-python.myst's 33 JAX lectures on the same four devices and on the CI runner, is [below](#lecture-pythonmyst-on-the-same-devices-and-the-ci-runner).

Every lecture-jax lecture run wholly in float32 and wholly in float64, on the M6 and the TITAN RTX, for [#86](https://github.com/QuantEcon/benchmarks/issues/86), is [below](#every-lecture-in-float32-and-in-float64-86).

## Results

Lecture time is the sum of the cell times, compile included, as a reader or a CI build pays it: the median of three runs, in seconds. The card is the TITAN RTX at `0b:00.0` in `qe-wharton1-gpu`; the Threadripper 2990WX is the CPU beside it; the M6 is `qe-mini1`'s CPU, and the M5 Pro is `qe-wharton2`'s. The last column is the cell that carries the most time on the slower of the card and the M6.

| Lecture | Precision, as written | TITAN RTX | Threadripper | M6 | M5 Pro | Faster | Heaviest cell |
|---|---|---|---|---|---|---|---|
| `overborrowing` | float32 | 18.3 | 325.3 | 442.7 | 66.0 | card 24.3× | #31: 438.3 s on the M6, 4.6 s on the card |
| `wealth_dynamics_jax` | float32 | 53.4 | 761.3 | 391.4 | 298.7 | card 7.3× | #37: 54.8 s on the M6, 6.3 s on the card |
| `schelling_shocks` | float32 | 12.1 | 347.4 | 86.2 | 78.0 | card 7.1× | #7: 85.6 s on the M6, 7.5 s on the card |
| `opt_invest` | float64 | 14.0 | 358.4 | 68.7 | 45.2 | card 4.9× | #32: 62.3 s on the M6, 6.5 s on the card |
| `hopenhayn` | float64 | 18.9 | 134.7 | 45.5 | 37.0 | card 2.4× | #35: 37.1 s on the M6, 7.6 s on the card |
| `kesten_processes_jax` | float32 | 10.7 | 98.2 | 22.9 | 25.2 | card 2.1× | #9: 6.4 s on the M6, 1.6 s on the card |
| `opt_savings_2` | float64 | 12.8 | 154.9 | 25.8 | 19.8 | card 2.0× | #33: 22.2 s on the M6, 5.3 s on the card |
| `inventory_ssd` | float64 | 7.1 | 24.9 | 3.8 | 3.6 | M6 1.9× | #0: 2.0 s on the card, 0.5 s on the M6 |
| `schelling_numpy` | float32 | 3.3 | 3.2 | 1.5 | 1.6 | M6 2.2× | #9: 2.7 s on the card, 1.3 s on the M6 |
| `newtons_method` | float64 | 150.8 | 165.9 | 66.3 | 69.4 | M6 2.3× | #12: 122.5 s on the card, 59.1 s on the M6 |
| `markov_asset_jax` | float64 | 9.2 | 59.4 | 3.6 | 3.9 | M6 2.5× | #8: 2.2 s on the card, 0.1 s on the M6 |
| `jax_intro_jax` | float64 | 23.7 | 37.3 | 8.3 | 8.4 | M6 2.9× | #64: 11.2 s on the card, 0.2 s on the M6 |
| `lucas_model_jax` | float32 | 17.3 | 15.3 | 5.3 | 5.6 | M6 3.3× | #4: 6.7 s on the card, 2.3 s on the M6 |
| `schelling_python` | float32 | 18.8 | 18.7 | 5.4 | 5.6 | M6 3.5× | #7: 18.2 s on the card, 5.2 s on the M6 |
| `ifp_egm_jax` | float64 | 156.2 | 153.5 | 42.4 | 48.8 | M6 3.7× | #11: 71.1 s on the card, 20.7 s on the M6 |
| `inventory_dynamics_jax` | float32 | 8.9 | 12.0 | 2.2 | 2.5 | M6 4.1× | #6: 1.7 s on the card, 0.3 s on the M6 |
| `arellano_jax` | float64 | 22.3 | 17.0 | 5.4 | 4.6 | M6 4.1× | #22: 5.3 s on the card, 0.4 s on the M6 |
| `schelling_jax_parallel` | float32 | 5.0 | 5.0 | 1.1 | 1.1 | M6 4.4× | #7: 3.3 s on the card, 0.3 s on the M6 |
| `mle_jax` | float64 | 11.7 | 9.3 | 2.0 | 2.3 | M6 5.7× | #0: 2.7 s on the card, 0.9 s on the M6 |
| `opt_savings_1` | float64 | 35.7 | 40.5 | 6.0 | 6.2 | M6 5.9× | #8: 15.2 s on the card, 2.0 s on the M6 |
| `ifp_dl` | float32 | 27.9 | 19.5 | 3.7 | 4.2 | M6 7.6× | #26: 13.3 s on the card, 2.5 s on the M6 |
| `short_path_jax` | float32 | 3.5 | 1.9 | 0.4 | 0.5 | M6 8.1× | #2: 1.2 s on the card, 0.0 s on the M6 |
| `autodiff` | float32 | 12.3 | 8.6 | 1.4 | 1.7 | M6 8.7× | #6: 2.2 s on the card, 0.2 s on the M6 |
| `job_search` | float64 | 9.1 | 5.7 | 1.0 | 1.3 | M6 8.8× | #0: 1.8 s on the card, 0.5 s on the M6 |
| `jax_nn` | float32 | 45.1 | 23.4 | 4.5 | 5.2 | M6 10.1× | #9: 34.6 s on the card, 1.7 s on the M6 |
| `keras` | float32 | 35.5 | 13.9 | 2.2 | 2.7 | M6 16.0× | #18: 16.0 s on the card, 0.9 s on the M6 |
| `aiyagari_jax` | float64 | 91.1 | 27.4 | 5.1 | 5.1 | M6 17.8× | #31: 55.2 s on the card, 2.7 s on the M6 |
| `schelling_jax` | float32 | 38.5 | 8.6 | 1.1 | 1.2 | M6 36.5× | #9: 34.8 s on the card, 0.7 s on the M6 |
| **All 28** | | **873** | **2,851** | **1,256** | **756** | | |

`about_jax` has no code cells, so 28 of the 29 are listed. Every cell ran without error, except the cell in `jax_intro_jax` that the lecture tags `raises-exception` to show an error.

What the table shows:

- **The M6 runs 21 of the 28 lectures faster than the card, 20 of them by more than 2×.** The Threadripper is fastest on none.
- **The card wins on the seven lectures with one large vectorised computation:** simulating a large population (`wealth_dynamics_jax`, `schelling_shocks`, `kesten_processes_jax`) or solving a large dynamic program (`overborrowing`, `opt_invest`, `hopenhayn`, `opt_savings_2`). There it is 2× to 24× ahead of the M6.
- **Over the whole set the card is faster, 873 s to 1,256 s, because of two lectures.** `overborrowing` and `wealth_dynamics_jax` take 834 s of the M6's 1,256 and 72 s of the card's 873.
- **Where the card loses, the work is sequential or small.**
    - `schelling_jax` calls a small jitted function once per agent from a Python loop, so each step pays the card's launch and sync latency: 34.8 s in one cell, against 0.7 s on the M6.
    - `keras` trains a small network for 2,000 full-batch steps, and `jax_nn` does the same in its slowest cell. Each step is a few small kernels, the pattern that is latency-bound in the precision benchmark's `kalman` workload. `aiyagari_jax`'s slow steps are diagnosed in [`../aiyagari_jax/`](../aiyagari_jax/).
    - Small lectures take 3 s to 12 s on the card, where the M6 takes 0.4 s to 2 s. On the card the first JAX operation costs 1 s to 2 s while CUDA starts (`short_path_jax`'s `inf = jnp.inf`: 1.16 s, against under 0.04 s on the M6). Each first call of a jitted function also costs more: `job_search` spends 1.4 s to 1.6 s on each model it builds, against 0.1 s on the M6.
- **`schelling_numpy` and `schelling_python` barely use JAX,** so their card column measures the Threadripper beside it, and their gap to the M6 is one CPU against another.
- **The M5 Pro runs the whole set fastest: 756 s, against the card's 873 s and the M6's 1,256 s.**
    - Across the 28 it is 5% slower than the M6 at the median. On the small lectures it is up to 1.3× slower (`job_search`).
    - On the large ones it is faster: `opt_invest` 1.5×, `wealth_dynamics_jax` and `opt_savings_2` 1.3×. It has 18 cores to the M6's 12.
    - The card still wins the same seven lectures, but by 1.5× to 6.4× rather than 2× to 24×.
- **The M6's `overborrowing` time is mostly swap.** Under `/usr/bin/time -l` on `qe-wharton2`, the lecture peaks at a 35.0 GB footprint ([`checks/overborrowing-memory.txt`](../results/qe-wharton2/2026-10-25/checks/overborrowing-memory.txt)), more than the M6's 32 GB. Its cell 31 takes 426 s to 459 s on the M6 and 62 s on the M5 Pro, though the two are otherwise close. So the card's 24.3× lead there is over the M6's memory; over the M5 Pro it is 3.6×.

`summarise_whole.py` prints a fuller table with each device's two slowest cells.

## The CI runner: the T4 and its own CPU

The lectures' CI builds on RunsOn's `g4dn.2xlarge`: a T4, and a Xeon Platinum 8259CL with 4 cores, 8 threads and 32 GB. The same set ran there three times on each, as above. The question is the one a build faces: on this runner, which lectures would build faster with `JAX_PLATFORMS=cpu`? Times are medians in seconds. The last column is the cell that carries the most time on the slower of the two.

| Lecture | Precision, as written | T4 | Xeon | Faster | Heaviest cell |
|---|---|---|---|---|---|
| `overborrowing` | float32 | 20.3 | out of memory | T4 | #31: 8.4 s on the T4; on the Xeon it asks for 33.4 GB |
| `schelling_shocks` | float32 | 19.2 | 462.6 | T4 24.1× | #7: 460.1 s on the Xeon, 16.0 s on the T4 |
| `opt_invest` | float64 | 17.8 | 194.1 | T4 10.9× | #32: 174.8 s on the Xeon, 10.5 s on the T4 |
| `wealth_dynamics_jax` | float32 | 167.7 | 1,369.3 | T4 8.2× | #40: 161.0 s on the Xeon, 13.8 s on the T4 |
| `markov_asset_jax` | float64 | 7.3 | 55.5 | T4 7.7× | #36: 50.3 s on the Xeon, 0.6 s on the T4 |
| `kesten_processes_jax` | float32 | 8.0 | 57.5 | T4 7.2× | #9: 12.5 s on the Xeon, 1.3 s on the T4 |
| `hopenhayn` | float64 | 18.5 | 124.7 | T4 6.7× | #35: 99.6 s on the Xeon, 9.2 s on the T4 |
| `opt_savings_2` | float64 | 16.1 | 67.7 | T4 4.2× | #33: 56.7 s on the Xeon, 9.2 s on the T4 |
| `jax_intro_jax` | float64 | 16.7 | 42.5 | T4 2.6× | #83: 11.4 s on the Xeon, 1.5 s on the T4 |
| `inventory_ssd` | float64 | 6.8 | 16.5 | T4 2.4× | #11: 6.5 s on the Xeon, 1.2 s on the T4 |
| `arellano_jax` | float64 | 15.9 | 31.7 | T4 2.0× | #15: 8.8 s on the Xeon, 2.9 s on the T4 |
| `schelling_jax_parallel` | float32 | 3.7 | 4.5 | T4 1.2× | #8: 2.2 s on the Xeon, 0.7 s on the T4 |
| `inventory_dynamics_jax` | float32 | 6.6 | 7.1 | T4 1.1× | #16: 1.2 s on the Xeon, 0.8 s on the T4 |
| `newtons_method` | float64 | 178.7 | 187.6 | T4 1.0× | #12: 156.2 s on the Xeon, 154.9 s on the T4 |
| `opt_savings_1` | float64 | 45.4 | 46.3 | T4 1.0× | #9: 20.1 s on the Xeon, 20.1 s on the T4 |
| `schelling_numpy` | float32 | 2.7 | 2.7 | Xeon 1.0× | #9: 2.2 s on the T4, 2.2 s on the Xeon |
| `schelling_python` | float32 | 18.2 | 18.1 | Xeon 1.0× | #7: 17.7 s on the T4, 17.6 s on the Xeon |
| `ifp_egm_jax` | float64 | 139.5 | 137.1 | Xeon 1.0× | #11: 66.1 s on the T4, 66.0 s on the Xeon |
| `lucas_model_jax` | float32 | 16.2 | 14.9 | Xeon 1.1× | #4: 6.3 s on the T4, 6.3 s on the Xeon |
| `autodiff` | float32 | 8.7 | 6.7 | Xeon 1.3× | #6: 1.7 s on the T4, 1.3 s on the Xeon |
| `job_search` | float64 | 6.0 | 4.4 | Xeon 1.4× | #0: 1.8 s on the T4, 1.8 s on the Xeon |
| `mle_jax` | float64 | 9.7 | 6.7 | Xeon 1.4× | #0: 2.4 s on the T4, 2.4 s on the Xeon |
| `short_path_jax` | float32 | 2.4 | 1.5 | Xeon 1.6× | #2: 0.6 s on the T4, 0.2 s on the Xeon |
| `jax_nn` | float32 | 32.7 | 18.9 | Xeon 1.7× | #9: 23.6 s on the T4, 10.6 s on the Xeon |
| `aiyagari_jax` | float64 | 66.1 | 36.7 | Xeon 1.8× | #31: 40.2 s on the T4, 16.4 s on the Xeon |
| `keras` | float32 | 26.6 | 13.0 | Xeon 2.0× | #18: 12.1 s on the T4, 5.8 s on the Xeon |
| `ifp_dl` | float32 | 27.0 | 11.8 | Xeon 2.3× | #26: 14.5 s on the T4, 7.1 s on the Xeon |
| `schelling_jax` | float32 | 17.2 | 5.7 | Xeon 3.0× | #9: 14.5 s on the T4, 3.9 s on the Xeon |
| **All 28** | | **922** | **2,946 for 27** | | |

What the table shows:

- **Precision doesn't decide which is faster.** Of the 13 float64 lectures, the T4 is clearly faster on 7, by 2.0× to 10.9×, and the CPU on 3, by 1.4× to 1.8×; the other 3 are within 5%. Across both precisions, the CPU wins where the work is small or sequential: training loops (`keras`, `jax_nn`, `ifp_dl`), a jitted function called once per agent from Python (`schelling_jax`), and small models (`job_search`, `mle_jax`, `short_path_jax`).
- **Building each lecture on the faster of the two would save about 95 s of the T4's 922 s,** if the lectures ran one after another. Five lectures carry 84 s of it: `aiyagari_jax`, `ifp_dl`, `jax_nn`, `keras` and `schelling_jax`.
- **Building everything on the CPU would take 3.3× as long, and `overborrowing` would fail.** Its cell 31 asks for 33.4 GB, more than the runner's 32 GB, though the T4 runs it in 8.4 s. Without it, the CPU takes 2,946 s against the T4's 901 s, and four lectures carry 2,151 s of that: `wealth_dynamics_jax`, `schelling_shocks`, `opt_invest` and `hopenhayn`.
- **The T4 and the TITAN RTX take about the same time over the set,** 922 s and 873 s. The TITAN is faster on 7 lectures, the large simulations and dynamic programs among them (`wealth_dynamics_jax`, 53 s against 168 s), and the T4 on the other 21, by up to 2.2× (`schelling_jax`). These runs don't separate why.
- **These runs are sequential.** A build executes several notebooks at once, sharing the one T4 or the 8 threads, which this doesn't measure.

## float32 against float64

The 13 lectures that set `jax_enable_x64`, listed in [`lectures-float64.txt`](lectures-float64.txt), each ran in float64 and then in float32, three times on each device. The table gives float64's median time over float32's, so above 1× float32 is faster. The last column says what float32 changes in what the lecture prints, from [`summarise_precision.py`](summarise_precision.py), and why, from the checks in [`checks/`](checks/).

| Lecture | TITAN RTX | Threadripper | M6 | M5 Pro | What float32 changes |
|---|---|---|---|---|---|
| `hopenhayn` | 1.21× | 0.97× | 1.81× | 1.37× | The equilibrium price comes out 12% higher (1.53 against 1.36), because float32 draws a different Monte Carlo sample. On float64's draws, float32 gives float64's price |
| `arellano_jax` | 1.19× | 1.33× | 1.65× | 1.49× | It stops sooner (342 to 361 iterations, against 399) at a different solution: the default region, bond prices and borrowing policy change |
| `inventory_ssd` | 1.09× | 1.56× | 0.91× | 1.08× | Nothing printed changes |
| `jax_intro_jax` | 1.07× | 1.23× | 1.30× | 1.24× | 11 cells print different numbers: different random draws, and arrays half the size |
| `opt_savings_1` | 1.04× | 1.04× | 1.10× | 1.09× | Nothing printed changes |
| `job_search` | 1.00× | 1.00× | 1.02× | 1.01× | Nothing printed changes |
| `newtons_method` | 1.00× | 1.02× | 1.01× | 1.01× | Newton's method converges in as many iterations or one fewer; only its printed errors differ |
| `mle_jax` | 0.89× | 0.91× | 0.94× | 0.93× | Newton–Raphson ends at NaN after 2 iterations, without an error, because float32 draws a different sample. On float64's sample, float32 gives float64's estimate |
| `opt_invest` | 0.90× | 0.66× | 0.74× | 0.64× | Policy iteration never settles, and runs to its 250-loop cap. Its policy is float64's at all but 1 of 15,000 states |
| `opt_savings_2` | 0.92× | 0.08× | 0.51× | 0.45× | Policy iteration never settles, and runs to its 250-loop cap. Its policy is float64's at all but 70 of 15,000 states |
| `ifp_egm_jax` | 0.34× | 0.34× | 0.42× | 0.41× | The Numba solve takes 2.5× to 3× as long, in about the same number of iterations: Numba's `np.interp` is slower on float32 arrays |
| `aiyagari_jax` | 0.08× | 0.10× | 0.12× | 0.13× | Policy iteration runs to its 10,000-loop cap at some capital values. Equilibrium capital is 8.092 (8.0937 on the Threadripper), against 8.0918 |
| `markov_asset_jax` | fails | fails | fails | fails | Its stability check fails, in every run on every device, because float32 draws a different start vector. From float64's start vector, float32 passes |
| **The 12 that ran in both,** float64 → float32 | **556 → 1,850 s** | **1,140 → 3,694 s** | **278 → 397 s** | **252 → 390 s** | |

What the table shows:

- **float32 is not a speed-up on the card for these lectures.** The TITAN RTX gains at most 1.21× (`hopenhayn`), though float32 is 24.5× faster for it on dense matmul in the precision benchmark. At the lectures' sizes the card isn't limited by float64 arithmetic.
- **Over the set, float32 is slower on every device:** 3.3× on the card and 1.4× on the M6. Where it is slower, a loop that stops at a tolerance takes longer or never stops, or code outside JAX slows down.
    - In `opt_invest` and `opt_savings_2`, policy iteration counts the policy points that change. In float64 that count reaches 0 after 10 to 12 loops; in float32 it stays at 1, so the loop runs to its cap of 250. That costs the card little. On the Threadripper, `opt_savings_2` takes 13× as long, mostly in cell #33, which reruns the solvers for 15 values of m: 1,867 s against 137 s.
    - In `aiyagari_jax`, policy iteration runs to its 10,000-loop cap at 2 of the lecture's 50 capital values ([`hpi_check.txt`](../results/qe-wharton1-gpu/2026-10-25/aiyagari_jax/checks/hpi_check.txt), diagnosed in [`../aiyagari_jax/`](../aiyagari_jax/)). Its sweep over β slows most: cell #36 takes 714 s on the card in float32, against 24 s.
    - In `ifp_egm_jax`, the Numba version of the solve converges in about the same number of iterations (2,203 against 2,192 on `qe-wharton1-gpu`), but takes 2.5× as long on the Macs and 3× on the Threadripper. The time goes in Numba's `np.interp`: on an M1 Pro, one application of the lecture's operator takes 2.2× as long on float32 arrays, and with a hand-written interpolation in its place the two precisions are within 11% ([`checks/float32.txt`](checks/float32.txt)).
- **`markov_asset_jax` fails in float32.** Cell #15 asserts that the model's spectral radius is below 1, using a 15-step power iteration. In float32 that estimate comes out at 1.026, against 0.905 in float64; the exact radius is 0.994 ([`checks/markov_asset-spectral-radius.txt`](../results/qe-wharton2/2026-10-25/checks/markov_asset-spectral-radius.txt)).
- **Three of the changes come from the random sample, not the arithmetic.** `jax.random` draws a different sample in float32 from the same key. Swapping only the sample between precisions moves `hopenhayn`'s price, `mle_jax`'s estimate and `markov_asset_jax`'s spectral-radius estimate with it, and float32 arithmetic on float64's sample gives float64's answers ([`checks/float32.txt`](checks/float32.txt)). In float64, across seeds, `hopenhayn`'s price has a standard deviation of 3.1% at the lecture's 200 draws, and `markov_asset_jax`'s 15-step check fails from 5 of 20 start vectors; `mle_jax` converges from all 20 seeds tried ([`checks/seeds.txt`](checks/seeds.txt)).
- **`arellano_jax` is the one lecture whose answer float32 arithmetic changes.** Its solve uses no random numbers. float64's solution is the same at tolerances from 1e-5 to 1e-10, but float32's borrowing policy differs at 4,222 of 12,801 states, by up to 8 grid steps, and its default region at 34 ([`checks/float32.txt`](checks/float32.txt)).
- **Mostly the same cells change on every device.** Where a lecture's printed numbers move in float32, the card, the Threadripper and both Macs flag largely the same cells.

A flagged cell marks where to look, not an error: the comparison counts every number a cell prints that is the same in all three float64 runs, convergence diagnostics among them. `summarise_precision.py` skips cells that run a shell command, such as `!nvidia-smi`, which print the machine's state.

## Every lecture in float32 and in float64 (#86)

[#86](https://github.com/QuantEcon/benchmarks/issues/86) asks whether lecture-jax's lectures need float64. Every one of its 29 lectures ran wholly in float64 and wholly in float32, three times each, on the M6 (`qe-mini1`'s CPU) and on the TITAN RTX at `0b:00.0` in `qe-wharton1-gpu`, under JAX 0.12.1, with lecture-jax at `e28bac4` (2026-12-07). `overborrowing` gave no result on the M6. One untimed run of each lecture in each precision saved its figures. The 16 lectures that draw from `jax.random` also ran in float64 on float32's sample (`--same-sample`), which tells a change caused by the sample from one caused by the arithmetic.

Times are each device's medians, float64 then float32, in seconds, with float64's over float32's in brackets: above 1× float32 is faster. The last column says what float32 changes in what the lecture prints, from `summarise_precision.py` and from reading the outputs side by side, the same-sample runs among them. As in the section above, a number counts as changed when all three float64 runs print it alike and float32 moves it by more than 0.1%; numbers that vary from run to run in either precision are named where they matter. The order is the card's ratio.

| Lecture | Written in | TITAN RTX: float64 / float32, s | M6: float64 / float32, s | What float32 changes in what the lecture prints |
|---|---|---|---|---|
| `wealth_dynamics_jax` | float32 | 164.4 / 54.8 (3.00×) | 990.1 / 529.5 (1.87×) | Timings, and its Gini coefficients, which vary from run to run in either precision (0.755 to 0.770). Its figures plot random simulations |
| `ifp_dl` | float32 | 77.3 / 27.9 (2.78×) | 4.3 / 4.1 (1.06×) | The training's best values, -42.9578 against -42.9857, and the solver's last error, 6.8e-6 against 9.0e-6, after the same 38 iterations. On float32's sample, float64 gives -42.9579 and 6.95e-6, so both follow the sample, the error nearly so |
| `schelling_shocks` | float32 | 30.4 / 11.8 (2.59×) | 489.8 / 89.4 (5.48×) | The counts of unhappy agents, which follow the random sample |
| `overborrowing` | float32 | 41.1 / 17.9 (2.29×) | stopped | Iteration errors, by 1% to 3% in iterations 1 to 4 and by 10% at iteration 15, and statistics in the third significant figure, after the same 23 iterations. The policy figure's curves are rougher in float32. On the M6 every run passed its memory cap |
| `jax_nn` | float32 | 57.3 / 45.0 (1.27×) | 5.4 / 4.7 (1.15×) | The validation errors, which follow the random initial weights |
| `kesten_processes_jax` | float32 | 13.5 / 11.1 (1.22×) | 42.3 / 23.7 (1.79×) | Nothing printed changes |
| `arellano_jax` | float64 | 21.0 / 17.9 (1.17×) | 7.1 / 4.0 (1.78×) | Value iteration stops at iteration 342 on the card and 358 on the M6, against 399 |
| `hopenhayn` | float64 | 17.9 / 15.3 (1.17×) | 53.4 / 27.6 (1.93×) | The equilibrium price, 1.528 against 1.364, and the prices across fixed costs, which follow the random sample |
| `mle_jax` | float64 | 10.4 / 8.9 (1.17×) | 2.3 / 2.0 (1.15×) | Newton–Raphson ends at NaN after 2 iterations. On float32's sample, float64 doesn't overflow |
| `newtons_method` | float64 | 150.5 / 132.7 (1.13×) | 75.8 / 63.5 (1.19×) | The size of Newton's last step, on the card: in the first equilibrium, 8.1e-6 after 6 iterations against 9.5e-12 after 5, and where the lecture turns float64 on, exactly 0.0, below float32's resolution, against 1.5e-15. The arrays the lecture asks for in float64 are truncated to float32 |
| `inventory_dynamics_jax` | float32 | 9.8 / 8.9 (1.10×) | 4.0 / 2.9 (1.37×) | The stock-out frequency, 0.4477 against 0.4469, which follows the random sample |
| `inventory_ssd` | float64 | 7.2 / 6.7 (1.08×) | 4.5 / 4.9 (0.92×) | Nothing printed changes |
| `schelling_jax_parallel` | float32 | 4.9 / 4.6 (1.06×) | 3.0 / 1.6 (1.88×) | The iterations to converge, 12 against 15, which follow the random sample |
| `short_path_jax` | float32 | 3.2 / 3.1 (1.04×) | 0.7 / 0.6 (1.10×) | Nothing printed changes |
| `opt_savings_1` | float64 | 36.1 / 34.9 (1.04×) | 6.4 / 5.7 (1.11×) | Nothing printed changes |
| `keras` | float32 | 37.5 / 36.5 (1.03×) | 2.5 / 2.4 (1.00×) | Only a timing. Its validation loss varies from run to run in either precision (0.041 to 0.044) |
| `lucas_model_jax` | float32 | 25.4 / 24.9 (1.02×) | 9.7 / 9.5 (1.03×) | Nothing printed changes |
| `jax_intro_jax` | float64 | 24.1 / 23.6 (1.02×) | 9.4 / 7.2 (1.31×) | Random draws, which follow the sample; byte counts, which halve; and a large sum in its seventh digit |
| `job_search` | float64 | 8.8 / 8.8 (1.00×) | 1.0 / 1.0 (1.03×) | Nothing printed changes |
| `schelling_python` | float32 | 18.3 / 18.3 (1.00×) | 5.2 / 5.2 (1.01×) | Nothing: the lecture is pure Python |
| `schelling_numpy` | float32 | 3.2 / 3.2 (0.99×) | 1.5 / 1.5 (1.01×) | Nothing: the lecture is NumPy only |
| `autodiff` | float32 | 12.1 / 12.5 (0.97×) | 1.6 / 1.5 (1.05×) | A regression's estimates, which follow the random sample, and an exercise's fit by gradient descent |
| `opt_savings_2` | float64 | 12.7 / 13.9 (0.92×) | 29.6 / 53.5 (0.55×) | Howard policy iteration runs to its 250-loop cap, against 10 loops |
| `schelling_jax` | float32 | 35.1 / 38.4 (0.92×) | 2.6 / 1.2 (2.24×) | Nothing printed changes |
| `opt_invest` | float64 | 13.7 / 15.3 (0.89×) | 77.8 / 81.5 (0.95×) | Howard policy iteration runs to its 250-loop cap on the card, against 12 loops. On the M6 it stops after 16 |
| `ifp_egm_jax` | float64 | 166.3 / 473.4 (0.35×) | 42.7 / 102.3 (0.42×) | The Numba solve, on the CPU, takes 229 s against 75 s beside the card and 50 s against 20 s on the M6 (cell 14, already compiled). The JAX solve takes 2,209 and 2,208 iterations, against 2,192 |
| `aiyagari_jax` | float64 | 87.9 / 1,056.5 (0.08×) | 5.7 / 25.3 (0.23×) | Equilibrium capital is 8.092 on the card and 8.0919 on the M6, against 8.0918. The household's solver iterates much longer at some prices: the sweep over β takes 688 s on the card, against 24 s |
| `markov_asset_jax` | float64 | 8.9 / fails | 4.0 / fails | Its spectral-radius check fails at 1.0257 in every run. Float64 on float32's sample fails it at the same radius |
| `about_jax` | float32 | 0 / 0 | 0 / 0 | No code |
| **The 27 that ran in both, on both devices** | | **1,049 / 2,109 s (0.50×)** | **1,878 / 1,056 s (1.78×)** | |

What the table shows:

- **Over the set, float32 is faster on the M6 and slower on the card.** On the card, `aiyagari_jax`'s float32 run takes 1,056 s against 88 s, and `ifp_egm_jax`'s Numba solve, which runs on the CPU beside the card, 229 s against 75 s. Without those two, float32 is faster on the card too: 579 s against 795 s.
- **Float64 costs the card at most 3× on these lectures** (`wealth_dynamics_jax`), although the TITAN RTX does float64 arithmetic at 1/32 of its float32 rate.
- **Many changes come from the random sample, not the arithmetic.** `jax.random` draws a different sample in float32 from the same key, and float64 on float32's sample reproduces float32's printed numbers in `autodiff`'s regression, `hopenhayn`, `ifp_dl`, `inventory_dynamics_jax`, `jax_nn`, `jax_intro_jax`'s draws, `schelling_jax_parallel` and `schelling_shocks`, and float32's failure in `markov_asset_jax`. In `mle_jax`, float64 on float32's sample doesn't overflow, though it needs more than its 100 iterations.
- **`opt_invest` differs from October's runs on the M6.** In October's float32 pass, on JAX 0.12.0.1 and lecture-jax at `4b939ec` (and, on the M6, macOS 27.0.1), its policy iteration ran to the 250-loop cap on every device. Here it does on the card, but stops after 16 loops on the M6. This isn't diagnosed.
- **`arellano_jax`'s solution changes more than its printout.** The figures of its solution look alike in both precisions, and its simulated time series follows the random sample, but October's check of the full solution, on an M1 Pro ([`checks/float32.txt`](checks/float32.txt)), found float32's borrowing policy different at 4,222 of 12,801 states and its default region at 34.
- **`overborrowing` has no M6 result.** Every run was stopped for its memory use. In the timed passes its memory footprint, as macOS's `footprint` counts it, reached 25 to 45 GB against a cap of 20 GB, while its peak resident memory was 2.2 to 10.8 GB, under the resident-memory watchdog's 20 GB. The first run was stopped by hand at 45 GB, after 9 minutes, and `footprint_guard.sh`, which reads `footprint`, stopped the other five within 25 seconds each. Of its untimed figure runs, the first attempt was stopped by hand when the Mac ran short of memory, the next pair by an 8 GB cap on resident memory, at 10 and 17 GB, and the last pair, after the timed passes, by `footprint_guard.sh`, at 21 and 22 GB. In October, run as written with no memory cap, it took 443 s on the M6.

### How it ran

- **The runner:** [`../run_lecture.py`](../run_lecture.py) at `e47cd58` (#87), with `--dtype float64` and `--dtype float32`. It sets `JAX_ENABLE_X64` before the lecture first imports JAX, and in float32 rewrites a lecture's `jax_enable_x64` line to `False`. [`lectures_set.sh`](lectures_set.sh) runs each lecture in float64 and then in float32 before the next, and every lecture once before any twice, with a cap on each lecture (`CAPS`). `FIGURES=1` saves each run's figures and `SAME_SAMPLE=1` adds `--same-sample`, and each tags its runs' file names.
- **Environments:** JAX 0.12.1 (with `jax-cuda13-plugin` and `jax-cuda13-pjrt` 0.12.1 on the card), and otherwise each machine's packages from its October lecture runs. `environment.txt` beside the results lists every package.
- **`qe-mini1`, timed:** [`m6_audit86_timed.sh`](../results/qe-mini1/2026-12-18/m6_audit86_timed.sh), on 2026-12-18 from 10:00:48 to 12:37:54 UTC, on macOS 27.2.1, in a quiet window agreed with the machine's Claude sessions, which kept running. The animated wallpaper wasn't playing and Photos analysis wasn't busy at the start, so nothing was paused. The three passes had 5.5 hours in all and used 2 hours 37 minutes. Each lecture's cap is in `caps-m6.txt`: at least 300 s, and three times October's slower time for a float64 lecture or five times for a float32 one, with `schelling_shocks`'s raised to 2,220 s after the untimed runs. `watchdog.sh` stopped any lecture whose resident memory passed 8 GB, or 20 GB for `overborrowing` (`memcaps-m6.txt`), and from 10:23 UTC `footprint_guard.sh` stopped `overborrowing` when its footprint passed 20 GB, and from 10:24 UTC any other lecture past 12 GB.
    - **The first `overborrowing` run made the Mac swap.** From 10:13:59 UTC until it was stopped at 10:22:51 UTC, the swap file grew from 3 GB to 49 GB, with 47.7 GB in use at its peak, and by 10:24:20 UTC, after the next `overborrowing` run had been stopped too, 3.7 GB was in use (`memory.txt`). Some lectures that ran before it in the first pass took 4% to 16% longer in the second and third, among them `opt_savings_2`'s float64 run (25.5 s, against 29.7 s and 29.6 s), `opt_invest` in both precisions (13% to 15%) and `arellano_jax` in float32 (3.5 s, against 4.0 s and 4.0 s), and a few took less, such as `mle_jax`'s float64 run (17% less). The medians come from the later passes.
- **`qe-mini1`, untimed:** [`m6_audit86_untimed.sh`](../results/qe-mini1/2026-12-17/untimed/m6_audit86_untimed.sh), on 2026-12-17 from 06:39 to 08:15 UTC. It was stopped at about 06:58 UTC, when the Mac ran short of memory during `overborrowing`, and resumed at 07:16 UTC under an 8 GB memory cap ([`m6_audit86_untimed_resume.sh`](../results/qe-mini1/2026-12-17/untimed/m6_audit86_untimed_resume.sh)). `schelling_shocks`'s float64 runs ran again, to 08:40 UTC, at a 2,220 s cap, after its first cap, 440 s, stopped them. `overborrowing`'s figure runs ran again after the timed passes, under the 20 GB cap, and were stopped again.
- **`qe-wharton1-gpu`:** [`titan_audit86.sh`](../results/qe-wharton1-gpu/2026-12-22/titan_audit86.sh), on 2026-12-22, under both cards' locks, on Ubuntu's kernel 7.0.0-44, NVIDIA driver 595.112.07 and Ubuntu's Python 3.12.3. Nothing else used either card: the card at `43:00.0` was at 0% and 1 MiB in all 25 of `state.txt`'s samples. The timed passes ran from 04:50:32 to 07:35:57 UTC, within a budget of 5 hours, and the untimed runs from 07:35:57 to 08:42:38 UTC, within 2.5 hours. [`titan_setup.sh`](../results/qe-wharton1-gpu/2026-12-22/titan_setup.sh) built the environment. Each lecture's cap, from [`caps_titan.py`](../results/qe-wharton1-gpu/2026-12-22/caps_titan.py), is at least 300 s and three times October's slower card time for a float64 lecture, or at least 600 s and 20 times October's card time for a float32 one, since float64 is slower on the card. No run reached its cap. Ubuntu's `apt-daily` timer fired at 06:06:45 UTC and had downloaded its packages by 06:07:43 UTC ([`apt-daily.txt`](../results/qe-wharton1-gpu/2026-12-22/apt-daily.txt)), during `hopenhayn`'s second float32 run and `ifp_dl`'s second float64 run: 15.5 s and 77.9 s, against 15.1 s and 15.3 s, and 77.0 s and 77.3 s. A `btop` monitor used about 2% of one core throughout. `state.txt` samples both cards every ten minutes.
- **Results files:** `lectures/results/<host>/<date>/whole/<lecture>/<platform>-<float64|float32>-<run>.json` for the timed runs, and `<date>/untimed/whole/<lecture>/` for the untimed ones, `-figures` or `-same-sample` in their names, with the figures as PNGs under `figures/`. The untimed runs are in a folder of their own so that `summarise_precision.py`, which reads `*-float64-*.json`, sees only the timed ones. Its totals cover every lecture that ran in both precisions on a device, so on the card they include `overborrowing`, unlike the table's last row:

```bash
python lectures/whole/summarise_precision.py lectures/results/qe-mini1/2026-12-18/whole lectures/results/qe-wharton1-gpu/2026-12-22/whole --lectures <lecture-jax's lectures/>
```

## lecture-python.myst, on the same devices and the CI runner

The 33 lectures in [lecture-python.myst](https://github.com/QuantEcon/lecture-python.myst) at `087518ec0` (2026-10-26) that import JAX, `sargent_surico` among them, listed in [`lectures-python.txt`](lectures-python.txt): as written, three runs each, on `qe-wharton1-gpu`'s TITAN RTX and the Threadripper beside it, on `qe-wharton2`'s M5 Pro, on `qe-mini1`'s M6, and on the lectures' CI runner, RunsOn's `g4dn.2xlarge`, on its T4 and on its own Xeon. Times are medians in seconds. The last column is the cell that carries the most time on the slower of the runner's two devices.

| Lecture | Precision, as written | T4 | Xeon | TITAN RTX | Threadripper | M5 Pro | M6 | Faster on the runner | Heaviest cell on the runner |
|---|---|---|---|---|---|---|---|---|---|
| `imp_sample` | float64 | 104.3 | 4,050.3 | 60.7 | 4,036.9 | 782.8 | 1,049.6 | T4 38.8× | #19: 2,510.1 s on the Xeon, 29.1 s on the T4 |
| `kesten_processes` | float32 | 5.0 | 153.3 | 6.6 | 160.5 | 39.1 | 40.7 | T4 30.4× | #8: 149.7 s on the Xeon, 0.1 s on the T4 |
| `ifp_advanced` | float32 | 22.3 | 596.5 | 18.5 | 740.4 | 161.4 | 140.5 | T4 26.8× | #13: 261.7 s on the Xeon, 7.2 s on the T4 |
| `aiyagari_egm` | float64 | 15.0 | 273.3 | 17.7 | 329.8 | 60.8 | 55.6 | T4 18.2× | #18: 131.6 s on the Xeon, 2.0 s on the T4 |
| `ak_aiyagari` | float32 | 28.2 | 236.1 | 26.8 | 287.9 | 45.4 | 47.9 | T4 8.4× | #60: 126.0 s on the Xeon, 7.4 s on the T4 |
| `mccall_model` | float32 | 9.0 | 72.0 | 11.5 | 118.3 | 26.7 | 23.4 | T4 8.0× | #21: 67.2 s on the Xeon, 1.5 s on the T4 |
| `ifp_opi` | float32 | 5.6 | 32.8 | 6.1 | 59.6 | 9.5 | 10.7 | T4 5.8× | #21: 13.5 s on the Xeon, 0.9 s on the T4 |
| `ifp_egm_transient_shocks` | float32 | 14.4 | 57.8 | 16.6 | 87.5 | 19.0 | 16.1 | T4 4.0× | #19: 38.6 s on the Xeon, 2.7 s on the T4 |
| `mccall_persist_trans` | float32 | 7.5 | 16.5 | 9.8 | 18.6 | 5.4 | 4.8 | T4 2.2× | #8: 4.6 s on the Xeon, 2.2 s on the T4 |
| `ifp_egm` | float32 | 7.4 | 13.8 | 9.1 | 19.6 | 3.6 | 3.4 | T4 1.9× | #18: 8.3 s on the Xeon, 1.3 s on the T4 |
| `mccall_model_with_sep_markov` | float32 | 23.2 | 40.9 | 30.6 | 51.0 | 11.3 | 9.6 | T4 1.8× | #26: 28.7 s on the Xeon, 2.1 s on the T4 |
| `ifp_discrete` | float64 | 9.7 | 15.9 | 9.8 | 13.5 | 3.0 | 3.4 | T4 1.6× | #9: 9.1 s on the Xeon, 2.4 s on the T4 |
| `mccall_risk` | float32 | 10.9 | 15.6 | 14.1 | 18.2 | 4.0 | 3.7 | T4 1.4× | #2: 5.4 s on the Xeon, 3.4 s on the T4 |
| `inventory_dynamics` | float32 | 12.1 | 13.0 | 15.9 | 16.3 | 4.4 | 3.8 | T4 1.1× | #16: 4.0 s on the Xeon, 0.8 s on the T4 |
| `career` | float32 | 5.9 | 5.4 | 8.0 | 6.3 | 1.6 | 1.3 | Xeon 1.1× | #0: 1.9 s on the T4, 2.0 s on the Xeon |
| `mix_model` | float64 | 86.0 | 76.7 | 103.9 | 86.3 | 19.4 | 18.3 | Xeon 1.1× | #17: 48.9 s on the T4, 19.9 s on the Xeon |
| `newton_method` | float64 | 49.4 | 44.1 | 50.8 | 39.8 | 16.2 | 15.5 | Xeon 1.1× | #40: 35.3 s on the T4, 34.7 s on the Xeon |
| `jv` | float32 | 8.9 | 7.4 | 12.5 | 8.8 | 2.4 | 2.3 | Xeon 1.2× | #8: 3.6 s on the T4, 2.5 s on the Xeon |
| `os_egm_jax` | float32 | 3.7 | 3.0 | 4.8 | 3.6 | 0.9 | 0.7 | Xeon 1.2× | #0: 1.9 s on the T4, 2.0 s on the Xeon |
| `lake_model` | float32 | 6.0 | 4.5 | 7.8 | 5.4 | 1.3 | 1.0 | Xeon 1.3× | #0: 2.0 s on the T4, 2.0 s on the Xeon |
| `aiyagari` | float64 | 12.5 | 9.1 | 12.9 | 14.3 | 2.5 | 2.4 | Xeon 1.4× | #27: 3.9 s on the T4, 2.6 s on the Xeon |
| `mle` | float32 | 10.0 | 7.0 | 13.1 | 8.0 | 2.4 | 2.6 | Xeon 1.4× | #0: 2.6 s on the T4, 2.7 s on the Xeon |
| `bayes_nonconj` | float32 | 44.8 | 28.1 | 54.6 | 33.0 | 6.8 | 5.9 | Xeon 1.6× | #4: 10.3 s on the T4, 8.3 s on the Xeon |
| `ar1_turningpts` | float32 | 200.5 | 115.7 | 236.6 | 149.8 | 29.7 | 24.9 | Xeon 1.7× | #11: 83.2 s on the T4, 48.3 s on the Xeon |
| `mccall_model_with_separation` | float32 | 10.0 | 5.3 | 15.7 | 6.5 | 1.4 | 1.1 | Xeon 1.9× | #7: 3.2 s on the T4, 1.3 s on the Xeon |
| `two_computation` | float64 | 38.3 | 20.2 | 37.0 | 25.8 | 4.5 | 4.1 | Xeon 1.9× | #66: 8.0 s on the T4, 3.2 s on the Xeon |
| `unemployment_linear` | float32 | 25.1 | 13.1 | 30.5 | 16.4 | 3.4 | 3.0 | Xeon 1.9× | #6: 14.4 s on the T4, 5.5 s on the Xeon |
| `unemployment_shocks` | float32 | 47.7 | 22.1 | 56.3 | 26.2 | 5.9 | 5.2 | Xeon 2.2× | #6: 28.1 s on the T4, 10.7 s on the Xeon |
| `mccall_fitted_vfi` | float32 | 42.8 | 19.4 | 56.7 | 23.5 | 4.0 | 3.5 | Xeon 2.2× | #16: 27.1 s on the T4, 9.1 s on the Xeon |
| `ar1_bayes` | float32 | 204.5 | 87.1 | 205.8 | 100.1 | 15.7 | 14.7 | Xeon 2.3× | #22: 61.5 s on the T4, 1.7 s on the Xeon |
| `back_prop` | float32 | 60.3 | 23.5 | 73.5 | 26.5 | 6.0 | 5.6 | Xeon 2.6× | #19: 18.2 s on the T4, 5.8 s on the Xeon |
| `endogenous_lake` | float32 | 498.8 | 24.0 | 587.2 | 38.9 | 5.0 | 4.1 | Xeon 20.8× | #14: 480.2 s on the T4, 19.4 s on the Xeon |
| `sargent_surico` | float64 | — | 874.2 | — | 833.5 | 158.0 | — | Xeon, as the lecture pins | The lecture pins JAX to the CPU, so the CPU's time is the runner's |
| **All** | | **1,630 for 32** | **6,978** | **1,822 for 32** | **7,411** | **1,463** | **1,529 for 32** | | |

Every run finished without an unexpected error, except the three runs of `sargent_surico` on the T4, the TITAN RTX and the M6, below. `ar1_bayes`'s times on `qe-wharton1-gpu` are from a re-run, also below.

What the table shows:

- **On the runner, the T4 wins the large computations and loses the small ones, as in lecture-jax.** It is ahead by more than 2× on 9 lectures, by 18× to 39× on `imp_sample`, `kesten_processes`, `ifp_advanced` and `aiyagari_egm`. Its own CPU is ahead by more than 2× on 5.
- **Building everything on the CPU would take 2.8× as long:** 6,978 s, against 2,504 s as the runner builds the lectures now, on the T4 except `sargent_surico`. `imp_sample` alone takes 4,050 s on the CPU, against 104 s on the T4.
- **Building each lecture on the faster of the two would save about 840 s, if the lectures ran one after another, and `endogenous_lake` carries 475 s of it.** Its cell 14 runs a Python bisection 1,200 times, over 8 separation rates and 150 levels of compensation, and each bisection step calls a jitted McCall solve whose `lax.while_loop` runs up to 2,000 small iterations. Each pays the card's launch and sync latency: the cell takes 480 s on the T4, 19 s on the Xeon and 3.6 s on the M5 Pro.
- **`sargent_surico` runs its JAX on the CPU on any machine,** because the cell that first imports JAX sets `jax_platform_name` to `cpu`, and the cells before it are NumPy. So its time on the runner is the Xeon's: 874 s, close to the 14m52s that QuantEcon/lecture-python.myst#1022 reports for the lecture on this runner once pinned to the CPU.
    - Under the card's `JAX_PLATFORMS=cuda` there is no CPU backend, so the lecture's JAX cells couldn't run, and `run_lecture.py` then failed at its own `jax.devices()` and wrote no result. The three runs' tracebacks are the `cuda-*.err` files beside the results.
    - `run_lecture.py` now resets the platform in that case, records the error as `platform_error`, and keeps the row with its failed cells. The TITAN RTX's runs used it: 13 cells fail, from cell 34 on, in all three, and the table leaves their time out.
- **The M5 Pro is faster than the T4 on 24 of the 32,** and over those 32 takes 1,305 s against the T4's 1,630 s. The T4 leads on the eight with one large computation, among them `imp_sample` (7.5×) and `kesten_processes` (7.8×).
- **On the M5 Pro, `sargent_surico` takes 158 s, 67 s of it in its NUTS cell.** QuantEcon/lecture-python.myst#1022 reports 309 s for the lecture on a laptop, 157 s of it in that cell, and the cell timing out after 2,400 s on the T4 before the lecture pinned JAX to the CPU.
- **The M6 is faster than the M5 Pro on 26 of the 32 lectures that ran on both, but slower over all of them: 1,529 s against 1,305 s, because of `imp_sample`.** That lecture takes 1,050 s on the M6 against 783 s on the M5 Pro, 638 s of it in cell 19 against 488 s. Without it, the M6 takes 480 s against the M5 Pro's 522 s. The M5 Pro has 18 cores to the M6's 12.
- **`sargent_surico` fails on the M6 from cell 15 on, in all three runs.** The lecture's solver calls SciPy's `ordqz` with `output='complex'`, which raises "the transformed matrix pair (A, B) would be too far from generalized Schur form; the problem is very ill-conditioned", and 27 cells fail in all. The M5 Pro ran the same packages without an error. SciPy 1.18.1 here uses Accelerate's LAPACK (`scipy.show_config()`), which comes with the OS, and the M6 runs macOS 27.0.1 where the M5 Pro runs 26.7.1. So the cause is in macOS 27's Accelerate or in the M6 itself; these runs can't tell which. The table leaves its time out.
- **On `qe-wharton1-gpu`, the card and its CPU split the lectures much as the runner's do.** The TITAN RTX is ahead of the Threadripper by more than 2× on 9 lectures, 8 of them among the T4's 9, and the Threadripper is ahead by more than 2× on 6, the Xeon's 5 among them.
- **The TITAN RTX is slower than the T4 on 28 of the 32 lectures both ran, by a median of 22%, and takes 1,822 s over them against the T4's 1,630 s.** It is faster on four: `imp_sample` (60.7 s against 104.3 s), `ifp_advanced` (18.5 s against 22.3 s), `ak_aiyagari` and `two_computation`. The Threadripper is slower than the Xeon by about as much, a median of 20%, on 29 of the 33, though it has 32 cores to the Xeon's 4. So the host may be what makes the difference on the card, but these runs don't separate it.
- **`ar1_bayes` failed at first on both of `qe-wharton1-gpu`'s devices, so its times there are from a re-run.** The first three runs on each failed from cell 8, the lecture's first PyMC sample, on, with 8 cells failing in all. PyTensor compiles a C module with `g++`, which needs Python's headers, and the environment's Python was Ubuntu's own 3.12.3 (`/usr/bin/python3.12`), whose headers (`python3.12-dev`) aren't installed. The runner's Python has its headers.
    - `ar1_rerun.sh` ran the lecture three times more on each device the same day. It used a venv on uv's own CPython 3.12.3, which ships its headers, with the same packages (its `uv pip freeze` is identical to `environment.txt`), and a fresh PyTensor cache. Every cell ran. On the card the first run took 213.6 s, against 205.8 s and 205.3 s, and on the CPU the three took 99.3 s to 100.6 s.
    - The failed runs are in [`ar1_bayes-no-headers/`](../results/qe-wharton1-gpu/2026-11-02/ar1_bayes-no-headers/), beside `lecture-python/`.

**Its environment** is lecture-jax's exact packages, JAX 0.12.0.1 among them, plus what these lectures install: NumPyro 0.22.0, ArviZ 1.3.0, PyMC 6.3.2 (PyTensor 3.3.4), pandas-datareader 0.11.1, yfinance 1.7.0, plotly 7.1.0 with kaleido, seaborn, scikit-learn, xarray and myst-nb (`environment.txt`). Some lectures download their data when they run, FRED series through pandas-datareader and a Stata file from QuantEcon/data-lectures, and that time counts. The run is `run.sh` beside the results, from 01:20 to 02:34 UTC on 2026-10-26; `state.txt` samples the machine every ten minutes, redacted as for its lecture-jax run. The M6 ran the same packages (its `environment.txt` is identical) from 07:20 to 08:38 UTC on 2026-11-02, from the `run.sh` one level up, which first ran the check below and the problem-type suite (#5). `qe-wharton1-gpu` ran the T4 runner's packages (its `environment.txt` lists the same packages at the same versions, once names are normalised) from 14:28 to 22:31 UTC on 2026-11-02, from the `wharton1_run.sh` one level up, which first ran the problem-type suite. `wharton1_setup.sh` beside it built that environment, and added Numba to the machine's existing benchmark environment, `~/bench/benchmarks/.venv`.

## Method

- **The lectures:** lecture-jax at `4b939ec` (2026-10-12), all 29 lectures except `intro`, `status`, `troubleshooting` and `zreferences`, listed in [`lectures.txt`](lectures.txt). Nothing in them was changed.
- **The runner:** [`../run_lecture.py`](../run_lecture.py) with `--dtype as-written`, so each lecture runs at the precision it sets. Every code cell runs through IPython in one fresh process with matplotlib's Agg backend, and is timed. Cells that only `!pip install` are skipped; their packages were installed beforehand.
- **Platforms:** `JAX_PLATFORMS=cuda` with `CUDA_VISIBLE_DEVICES=0` in PCI bus order for the cards, and `JAX_PLATFORMS=cpu` for the CPUs, with JAX's defaults otherwise.
- **`qe-wharton2`:** `main` at `736a9ee`, on 2026-10-25 from 22:06 to 22:44 UTC, with the M6's exact packages and the current `run_lecture.py`. Before the runs the new environment's bytecode was compiled and each package imported once: on this machine the first imports took 48 s, against 1.6 s after, while its security software checked the new files.
- **The CI runner, for lecture-python.myst:** the workflow's `run_lectures` job with `lecture-python` (#19), [run 41271786393](https://github.com/QuantEcon/benchmarks/actions/runs/41271786393) at `5d022e1` on that PR's branch, on 2026-11-01: the T4's job from 04:07 to 05:57 UTC, and the Xeon's, on a second instance, from 04:07 to 10:03 UTC. Both installed the M5 Pro run's packages without `appnope`, and their `environment.txt` files are identical.
- **`qe-wharton1-gpu`, for lecture-python.myst:** [`wharton1_run.sh`](../results/qe-wharton1-gpu/2026-11-02/wharton1_run.sh) at `5fbf033`, under project-econ-on-ai-hardware's machine lock, on 2026-11-02 from 14:28 to 22:31 UTC. Each lecture ran on the card and then on the CPU before the next, and each had the runner's cap of two hours. No GitHub runner was on the machine, and nothing else used either card: the benchmark was the only process on the card at `0b:00.0`, and the desktop's card at `43:00.0` was at 0% in all 76 samples in `state.txt`. `ar1_bayes` ran again from 22:47 to 23:02 UTC, from `ar1_rerun.sh`, also under the lock. `ar1_rerun-state.txt` and `lecture-python/lectures-set-ar1.log` record that run.
- **The T4 runner:** the workflow's `run_lectures` job (#10) at `8493bbf`, which is `main` with that job added, on 2026-10-25 from 09:37 to 12:55 UTC. Each lecture ran on the T4 and then on the Xeon before the next.
- **Three runs of each lecture on each device,** interleaved: every lecture once, then again, so a slow spell on a machine spreads across lectures rather than landing on one. The tables use medians. On the M6 the first run of a few lectures was up to 2× slower than the other two (`jax_nn`: 10.1 s against 4.4 s and 4.5 s).
- **An hour's cap on each lecture.** None reached it.
- **Environments:** one per machine, JAX 0.12.0.1 (`precision/constraints.txt`), with `jax[cuda13]` on `qe-wharton1-gpu`, and the lectures' imports. The T4 runner installed the TITAN RTX run's exact packages from its `environment.txt`. `environment.txt` beside the results lists every package.
- **`qe-mini1`'s agents and its animated wallpaper were paused** for its runs, from 16:45 to 17:49 AEDT on 2026-10-25, and resumed after. `state.txt` records the machine before, during and after. No GitHub runner process was on `qe-wharton1-gpu`.
- **For lecture-python.myst on 2026-11-02, `qe-mini1`'s Claude sessions were left running,** because stopped for hours they lose their Remote Control connection and exit. They kept a quiet window instead, with no builds, tests or Python runs. Only macOS's Photos analysis (`mediaanalysisd`, `photoanalysisd`) would have been paused, had it been busy when a step began, and it wasn't.
    - **A check first,** in [`check/`](../results/qe-mini1/2026-11-02/check/): six lecture-jax lectures whose three runs on 2026-10-25, with the agents paused, were within 2% of each other came within 0.6% of that day's medians. Precision's Phase 0 matrix came within 5% of that day's in 34 of its 45 cells, with a median ratio of 1.002; six cells were slower, by up to 17%, and five faster.
    - **Over the run, everything but the benchmark used 865 s of CPU in 9,466 s,** 9% of one of the 12 cores (`cputimes.txt`). `mediaanalysisd` took 225 s, mostly in one burst at about 07:24 UTC, during the first run of `ar1_bayes` (18.9 s, against 14.7 s and 14.6 s); a hardware monitor, `macmon`, 124 s; and the four Claude sessions 174 s. `samples.txt` has the busiest processes each minute.
- **`qe-wharton2` is a guest machine, so nothing on it was paused.** Its console had been idle for 26 hours and stayed idle, it ran on AC power with the lid open, and macOS reported no thermal or performance warning. Its managed endpoint agents ran throughout, at most about 14% of one of its 18 cores. `state.txt` samples it every ten minutes, with the console user's name and the managed software's names redacted.
- **Expected errors:** `qe-wharton1-gpu` and `qe-mini1` ran `run_lecture.py` as it was before it recorded each cell's tags; the T4 runner and `qe-wharton2` ran the current one. The cells run are the same. `summarise_whole.py` reads the tags from the lecture's source with the current `code_cells`, so a cell tagged `raises-exception` counts as expected in these runs too.
- **The float32 pass:** [`lectures_set.sh`](lectures_set.sh) at `e5b3f8f` with `DTYPES="float64 float32"` and `LIST=lectures-float64.txt`, so each lecture runs with `--dtype float64` and then `--dtype float32` on each device before the next. On `qe-mini1` from 23:17 to 23:51 UTC on 2026-10-25, with its agents paused; on `qe-wharton2` from 23:16 to 23:49 UTC, with nothing paused; and on `qe-wharton1-gpu`, card and CPU, from 23:15 UTC to 05:25 UTC on 2026-10-26, with both cards idle at the start and the end. `float32-pass-state.txt` and `lectures-set-float32.log` beside each host's results record the runs.
- **No cross-device check of the outputs.** The runs didn't use `--record`, so a device that changed a lecture's answer would show only as an error. Each cell's last 3,000 characters of output are kept in the results, for a check later.

## Running it

[`lectures_set.sh`](lectures_set.sh) runs every lecture in `lectures.txt` from `~/bench/lectures-all`, which holds `.venv`, `lectures/<lecture>.md` and a copy of `run_lecture.py`:

```bash
./lectures_set.sh results 3 cuda cpu     # qe-wharton1-gpu: the card and the CPU beside it
./mac_lectures.sh                        # qe-mini1: pauses the wallpaper and its decoder, then ./lectures_set.sh results 3 cpu
./lectures_set.sh results 3 cpu          # qe-wharton2, from precision/runs/2026-10-25/wharton2_run.sh
ROOT=~/bench/lectures-python ./lectures_set.sh results 3 cpu   # lecture-python.myst, from lectures-python.txt
ROOT=~/bench/lectures-python CAP=7200 ./lectures_set.sh results 3 cuda cpu   # the same on qe-wharton1-gpu
python lectures/whole/summarise_whole.py lectures/results/*/2026-10-25/whole --lectures <directory of the lectures' .md files>
```

[`mac_lectures.sh`](mac_lectures.sh) pauses `qe-mini1`'s animated wallpaper and its video decoder (`VTDecoderXPCService`) with SIGSTOP and resumes them on exit, even after a failure. It paused the agents too on 2026-10-25, but no longer does: they're left running, as on 2026-11-02, so agree a quiet window with them before the run.

On RunsOn, the workflow's `run_lectures` job runs a lecture set three times on the GPU and its host CPU of `lectures_instance`, by default the T4's `g4dn.2xlarge` that the lectures' CI uses. It installs the exact packages of the TITAN RTX run, from that run's `environment.txt`, and uploads the results as an artifact.

| `run_lectures` | Lectures | Packages added | Jobs | Each lecture's cap | The job's cap |
|---|---|---|---|---|---|
| `lecture-jax` | `lectures.txt`, lecture-jax at `4b939ec` | None | One: the card, then the CPU, lecture by lecture | One hour | Five hours |
| `lecture-python` | `lectures-python.txt`, lecture-python.myst at `087518ec0` | The M5 Pro run's, from its `environment.txt` without the macOS-only `appnope` | Two in parallel, the card and the CPU on an instance each | Two hours | Ten hours |

`lectures_set.sh` takes the cap per lecture from `CAP`, in seconds.

## Results files

`lectures/results/<host>/2026-10-25/whole/<lecture>/<platform>-as-written-<run>.json`, one per run: every cell's time, first line, success and tail of output, with the flags, the JAX version and device, and the `env` block from `precision/env_info.py`. Beside them are each machine's `environment.txt` and `lectures-set.log`, and on `qe-mini1` and `qe-wharton2`, `state.txt`. `qe-wharton2`'s memory check is in `checks/` beside its `whole/`, with the `markov_asset_jax` check. lecture-python.myst's runs are under `lecture-python/` in place of `whole/`, dated by their run, and the CI runner's two logs are `lectures-set-cuda.log` and `lectures-set-cpu.log`. The float32 pass's runs are `<platform>-float64-<run>.json` and `<platform>-float32-<run>.json`, beside the as-written ones. The M6's lecture-python.myst run has its run's files one level up, beside `lecture-python/`: `run.sh`, `state.txt`, `samples.txt` and `cputimes.txt`, with the check's results in `check/`.
