# Unit-level clock gating

This branch adds per-unit clock gating to the shader core and to AccelWattch. It models the energy of execution units that sit idle with their clock still running, and how much of it clock gating removes.

With none of the options below set, the simulator behaves like upstream. The branch is based on `accel-sim/gpgpu-sim_distribution` `dev` at `4195dd4f`.

## What it models

The gateable unit types are `SP` (FP32), `DP` (FP64), `INT`, `SFU`, `TENSOR` and `TEX`. The load/store pipeline is never gated. If the config has a specialized unit named `TENSOR` (Accel-Sim trace mode), that unit is gated and the unused built-in `tensor_core` units are skipped.

In every core cycle, each gateable unit is in one of these states:

| State | Can issue? | Energy charged |
|---|---|---|
| ON, busy | yes | the instruction's normal energy |
| ON, idle | yes | `idle_clock_frac` per cycle |
| GATED | no | none |
| WAKING | no, the instruction waits | `idle_clock_frac` per cycle, plus `wakeup_energy` once |

Energy is given in **warp-ops**. One warp-op is the energy AccelWattch charges for one full-warp instruction on that unit. Idle and wake-up energy go into the same AccelWattch counter as the unit's instructions, so they appear in that unit's power line. They do not change which static-power category AccelWattch picks.

Only dynamic clock energy is modeled. Leakage is not reduced, and the gating controller's own power is not included.

## Options

| Option | Default | Meaning |
|---|---|---|
| `-gpgpu_unit_gating_policy` | `0` | `0` off, `1` gate after an idle threshold, `2` predictive |
| `-gpgpu_unit_gating_units` | `SP,DP,INT,SFU,TENSOR,TEX` | unit types that may be gated |
| `-gpgpu_unit_idle_clock_frac` | `0` | energy of one idle, clocked cycle, in warp-ops |
| `-gpgpu_unit_gating_wakeup_energy` | `0` | energy of one wake-up, in warp-ops |
| `-gpgpu_unit_gating_wakeup_latency` | `2` | cycles from the wake-up request until the unit can issue |
| `-gpgpu_unit_gating_idle_threshold` | `16` | idle cycles before gating (policy 1, and the fallback for policy 2) |
| `-gpgpu_unit_gating_history_weight` | `0.25` | policy 2: weight of the newest idle period in the prediction |
| `-gpgpu_unit_gating_early_wake` | `0` | start waking a unit one pipeline stage early |

`idle_clock_frac`, `wakeup_energy` and `wakeup_latency` take one value for all types, or six comma-separated values in the order `SP,DP,INT,SFU,TENSOR,TEX`.

An idle threshold of `0` gates the unit in the same cycle it becomes empty, so no idle cycle is charged.

Policy 2 keeps a moving average of each unit's idle-period length. It gates at once if the prediction is at least the break-even time (`wakeup_energy / idle_clock_frac + wakeup_latency`), and otherwise uses the threshold.

## Example

Run the workload twice with the **same** `idle_clock_frac` and compare the two runs. The values here are placeholders. The ones we measured are in [gating_parameters.csv](https://github.com/huygnguyen04/accel-sim-framework/blob/unit-clock-gating/results/gating_parameters.csv).

Ungated baseline:

```bash
accel-sim.out -trace kernelslist.g -config gpgpusim.config -config trace.config \
  -power_simulation_enabled 1 -accelwattch_xml_file accelwattch_sass_sim.xml \
  -gpgpu_unit_gating_policy 0 -gpgpu_unit_idle_clock_frac 0.1
```

Gated:

```bash
accel-sim.out -trace kernelslist.g -config gpgpusim.config -config trace.config \
  -power_simulation_enabled 1 -accelwattch_xml_file accelwattch_sass_sim.xml \
  -gpgpu_unit_gating_policy 1 -gpgpu_unit_idle_clock_frac 0.1 \
  -gpgpu_unit_gating_idle_threshold 0 -gpgpu_unit_gating_wakeup_latency 0
```

Upstream AccelWattch charges idle units nothing, so do not compare a gated run against a run with `idle_clock_frac` left at 0.

## Output

The simulation log gets one line per unit type, summed over all units of that type and over all kernels so far:

```
unit_gating[SP] busy = N idle_on = N gated = N waking = N wakeups = N wake_stall = N
```

All values except `wakeups` are unit-cycles, counted while the SM is active. `wake_stall` counts cycles an instruction waited for a unit to wake.

## Where the code is

- `src/gpgpu-sim/shader.cc`: `unit_gating_step` (state machine and policies) and `unit_gating_charge` (energy accounting)
- `src/gpgpu-sim/shader.h`: option parsing, per-unit state and statistics
- `src/gpgpu-sim/gpu-sim.cc`: option registration
- `src/gpgpu-sim/power_interface.cc`, `src/accelwattch/gpgpu_sim_wrapper.{h,cc}`: keep gating energy separate from real unit activity
