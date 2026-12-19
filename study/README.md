# Aviary Zen 5 Microarchitecture Study

This directory contains the complete empirical evaluation, raw AMD Zen 5 hardware PMU datasets, plotting script, and publication-grade figures for the **Aviary multi-tier sBPF LLVM JIT compiler** (`Condor T1` + `Peregrine T2`) versus `Parrot-Opt` (`T0`) on real Solana mainnet traffic.

> **Full Paper:** Read [`MICROARCHITECTURE_STUDY.md`](MICROARCHITECTURE_STUDY.md) for the complete architecture walkthrough, hardware PMU methodology, per-program analysis, and negative A/B ablation studies.

## Headline Results (AMD EPYC 9275F Zen 5, 2,299 Mainnet Slots, 102.6B CU)

- **Mainnet `PEREGRINE T2+` Pure Hits (93.6% of T2-arm CU):** **`2.04×`** over `Parrot-Opt` (`4,504.0` vs `9,192.5` cycles/kCU, **−51.0%**)
- **Mainnet `PEREGRINE T2+` Full Arm (all T2 programs):** **`1.93×`** (`4,771.9` cycles/kCU), **`Condor T1`:** **`1.65×`** (`5,587.2` cycles/kCU)
- **8-Counter Zen-5 Hardware PMU (0% multiplexing, Pure T2 vs T0):**
  - Retired instructions: **−30.4%** (`11,173.8 -> 7,775.1 / kCU`)
  - IPC: **+41.8%** (`1.22 -> 1.73`)
  - Branch mispredictions: **−74.3%** (`52.57 -> 13.49 / kCU`)
  - L1I misses: **−62.8%** (`68.30 -> 25.38 / kCU`) | L1D misses: **−30.8%** (`248.70 -> 172.06 / kCU`)
  - iTLB misses: **−69.3%** (`1.885 -> 0.578 / kCU`) | dTLB misses: **−65.7%** (`2.624 -> 0.901 / kCU`)
- **Live Mainnet Tip Steady-State (post-warmup `queued=0`):** Pure steady-state wall-clock delta `1.60×` Whole-Chain / `1.68×` Promoted T1+ / `1.73×` Peregrine T2+ / **`1.82×` Pure T2 Hits** (`812.4 ns/kCU`); live 0%-mux PMU `1.72×–1.76×` Pure T2 Hits
- **5-Way Matched Mainnet Ladder (58 programs, 96.4% steady-state CU):** `Parrot OG` (`2,467 ns/kCU`) → `Legacy JIT` (`1,694`) → `Parrot-Opt` (`1,526`) → `Condor T1` (`996`) → `Peregrine T2` (`921`, Pure T2 Hits `812` = **`3.04×` vs Parrot OG**, **`2.09×` vs Legacy JIT**)
- **Isolated Microbenchmarks & Bare-Metal Ceiling:** **2.48×** (`falcon512`, within **`1.77×`** of `-C target-cpu=native` Zen-5 Rust `6,438 ns`, closing **77.3%** of gap), **3.37×** (`token2022_single_region`, `4.17×` of native Rust `59.6 ns`, **75.7%** gap closed), **3.45×** (`token2022_direct_30accts_warm`), **2.52×** (`token2022_direct_30accts_cold_map`)
- **Determinism & Tests:** **0 mismatches** across both 2,299-slot mainnet passes (bank hash `4WSMJMShUNi6rnKKC5QxcFkdCyAYT8FbtuJ8WJwkazq5`), **402/402** `solana-sbpf` tests passing.

## Figures

| Figure | Description |
|---|---|
| [`figures/fig1_tier_speedup_and_pmu_overview.png`](figures/fig1_tier_speedup_and_pmu_overview.png) | Mainnet execution cost across cohorts & all 8 zero-multiplexing Zen 5 PMU counters |
| [`figures/fig2_top_mainnet_programs_speedup.png`](figures/fig2_top_mainnet_programs_speedup.png) | Per-program `Condor T1` & `Peregrine T2` speedups across top 20 Solana mainnet programs |
| [`figures/fig3_memory_hierarchy_and_frontend.png`](figures/fig3_memory_hierarchy_and_frontend.png) | L1I, Branch Misprediction, L1D, and stacked iTLB+dTLB breakdown per program |
| [`figures/fig4_ipc_vs_insn_decomposition.png`](figures/fig4_ipc_vs_insn_decomposition.png) | `(Insns/kCU, IPC)` trajectory proving Condor T1 lifts IPC (+40%) while Peregrine T2 cuts instructions (−30.4%) |
| [`figures/fig5_optimization_progression_and_microbench.png`](figures/fig5_optimization_progression_and_microbench.png) | Optimization campaign trajectory (cycles + L1D misses) and isolated microbenchmarks |
| [`figures/fig6_five_way_ecdf_overview.png`](figures/fig6_five_way_ecdf_overview.png) | 5-Way Mainnet ECDF (CU-weighted & unweighted) and cost summary across Parrot OG, Legacy JIT, Parrot-Opt, Condor T1, Peregrine T2 |
| [`figures/fig7_five_way_timing_and_steady_state.png`](figures/fig7_five_way_timing_and_steady_state.png) | 5-Backend program timing KDE density and Live Steady-State vs Saturated Replay regime comparison |

## Directory Structure

```text
study/
├── README.md                                  # Quick index & reproduction commands
├── MICROARCHITECTURE_STUDY.md                 # Complete Zen 5 microarchitecture study
├── generate_figures.py                        # Reproducible matplotlib figure generator
├── data/
│   ├── pmu_mem_latest.{json,txt}              # 2,299-slot saturated mainnet PMU pass (mem, 0% mux)
│   ├── pmu_core_latest.{json,txt}             # 2,299-slot saturated mainnet PMU pass (core, 0% mux)
│   ├── pmu_mem_steady.{json,txt}              # Live mainnet steady-state PMU pass (mem, 0% mux)
│   ├── pmu_core_steady.{json,txt}             # Live mainnet steady-state PMU pass (core, 0% mux)
│   ├── steady_wallclock_delta.txt             # Pure steady-state live wall-clock delta (315s -> 585s)
│   ├── report_warm_start.json                 # Live steady-state start snapshot (315s, queued=0)
│   ├── report_warm_end.json                   # Live steady-state end snapshot (585s)
│   ├── report_steady_cumulative.{json,txt}    # Live mainnet cumulative report (585s)
│   ├── report_legacy_jit.{json,txt}           # 3,017-slot upstream Agave Legacy JIT mainnet run
│   ├── report_parrot_og.{json,txt}            # Live mainnet Parrot OG baseline run
│   ├── microbench_final.txt                   # Final aviary_vs_parrot_opt microbenchmark log
│   └── native_x86_ceiling.txt                 # Native Rust x86-64 / Zen 5 speed-of-light runs
└── figures/
    ├── fig1_tier_speedup_and_pmu_overview.png
    ├── fig2_top_mainnet_programs_speedup.png
    ├── fig3_memory_hierarchy_and_frontend.png
    ├── fig4_ipc_vs_insn_decomposition.png
    ├── fig5_optimization_progression_and_microbench.png
    ├── fig6_five_way_ecdf_overview.png
    └── fig7_five_way_timing_and_steady_state.png
```

## Regenerating the Figures

```bash
uv run --with matplotlib --with numpy --with scipy python3 study/generate_figures.py
```
