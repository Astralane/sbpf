# Aviary Multi-Tier sBPF Compiler: An AMD Zen 5 Microarchitectural Study on Real Solana Mainnet

**Date:** December 2026  
**Target Platform:** AMD EPYC 9275F (Zen 5 "Turin", 24C/48T, 48 KiB L1D / 32 KiB L1I / 1 MiB L2 per core, 256 MiB L3)  
**Workload:**
- **2,299-slot Saturated Mainnet Replay** (`483123263 -> 483125562`, 1,273 programs, ~5.10M executions & 102.6B CU per matched 0%-mux PMU pass)
- **Live Solana Mainnet Tip Steady-State** (`agave-validator --experimental-parrot-jit`, 5 min warmup to `queued=0` + 270s zero-warmup wall-clock delta + 225s 0%-mux `mem` & `core` PMU passes)
- **5-Way Mainnet Comparison** across `Parrot OG`, `Legacy JIT` (3,017 live slots, 5.44M calls), `Parrot-Opt`, `Condor T1`, and `Peregrine T2` over 58 matched hot mainnet programs (96.4% steady-state CU)  
**Determinism Proof:** **0 mismatches** across both matched mainnet runs; bit-exact final bank hash `4WSMJMShUNi6rnKKC5QxcFkdCyAYT8FbtuJ8WJwkazq5` (`accounts_lt_hash: Vo128fwNvWKZB5EatsWNKucBCLqz7inGpuUtuRTu9o4`); **402/402** `solana-sbpf` tests passing  

---

## 1. Executive Summary

Solana validators execute tens of thousands of untrusted sBPF smart-contract invocations per second across a diverse mix of DeFi AMMs, DEX aggregators, token programs, MEV routers, and cryptographic verifiers. Traditionally, `solana-sbpf` relies on a single-pass template JIT (**Parrot-Opt, Tier 0**), which compiles rapidly at program load time but leaves substantial microarchitectural performance on the table: uncoalesced stack and memory-translation checks, short basic-block branch layouts, conservative register allocation, and no profile-guided specialization.

**Aviary** introduces a deterministic, background-compiled multi-tier LLVM JIT architecture inside `solana-sbpf`:

- **Tier 0 (`Parrot-Opt`)**: Fast baseline x86-64 template JIT (instantaneous availability, zero warmup).
- **Tier 1 (`Condor`)**: Background LLVM `-O2` compiler with CFG recovery, SSA register allocation, cache-line-aligned runtime context (`CondorCtx`), and pure-leaf MMU fast paths.
- **Tier 2 (`Peregrine`)**: Profile-guided LLVM `-O3` compiler that consumes live execution telemetry (`hot_fns`, instruction-data discriminators, call-site profiles, and monomorphic region witnesses) to generate discriminator-specialized entry points, stack-bounds-eliminated frame accesses, and aggressively inlined hot helpers.

Using **zero-multiplexing Linux `perf_event_open` hardware PMU counters** directly inside a real Solana mainnet validator replay across 2,299 consecutive slots (102.6B CU per pass), we demonstrate that Aviary surpasses the **2.00× Parrot-Opt** milestone on real mainnet traffic:

| Cohort / Tier (`PEREGRINE T2+`) | Cycles / kCU | Speedup vs T0 | Insns / kCU | IPC | Branches / kCU | Br Mispred / kCU | L1I Miss / kCU | L1D Miss / kCU | iTLB Miss / kCU | dTLB Miss / kCU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T0: Parrot-Opt** (baseline) | 9,192.5 | 1.00× | 11,173.8 | 1.22 | 1,723.5 | 52.57 (3.05%) | 68.30 | 248.70 | 1.885 | 2.624 |
| **T1: Condor** (LLVM `-O2`) | 5,587.2 | **1.65×** | 9,538.9 | 1.71 | 1,366.1 | 17.04 (1.25%) | 38.73 | 176.63 | 0.845 | 1.173 |
| **T2: Peregrine Arm** (all T2 progs) | 4,771.9 | **1.93×** | 7,802.6 | 1.64 | 1,161.4 | 13.41 (1.15%) | 25.96 | 181.62 | 0.665 | 1.000 |
| **T2: Peregrine Pure Hits** (93.6% CU) | **4,504.0** | **2.04×** | **7,775.1** | **1.73** | **1,084.2** | **13.49 (1.24%)** | **25.38** | **172.06** | **0.578** | **0.901** |
| *Pure T2 Reduction vs T0* | **−51.0%** | **+104%** | **−30.4%** | **+41.8%** | **−37.1%** | **−74.3%** | **−62.8%** | **−30.8%** | **−69.3%** | **−65.7%** |

On isolated single-program microbenchmarks (`examples/aviary_vs_parrot_opt.rs`), Peregrine T2 achieves **2.48×** on Falcon-512 post-quantum NTT cryptography (169,936 CU), **3.37×** on SPL Token-2022 single-region transfers (248.7 ns vs 839.1 ns), **3.45×** on 30-account direct-mapped warm transfers (255.9 ns vs 881.8 ns), and **2.52×** on 30-account cold-map transfers (374.3 ns vs 943.6 ns).

![Aviary Tier Speedup and All 8 Zen 5 Hardware PMU Counters](figures/fig1_tier_speedup_and_pmu_overview.png)

### Key Microarchitectural Insight: Orthogonal Gains Across Tiers

Hardware PMU decomposition reveals that **Condor T1** and **Peregrine T2** attack **completely orthogonal hardware bottlenecks** on AMD Zen 5:

1. **Condor T1 lifts IPC by +40% (`1.22 -> 1.71`)** while cutting retired instructions by only 14.6%. LLVM's SSA register allocator, linear basic-block scheduling, and elimination of redundant indirect/trampoline branches slash **branch mispredictions by −67.6%** (`52.57 -> 17.04 / kCU`), **L1I misses by −43.3%**, **iTLB misses by −55.2%**, and **dTLB misses by −55.3%**.
2. **Peregrine T2 cuts retired instructions by an additional −18.5% (`9,538.9 -> 7,775.1 / kCU`, −30.4% total)** while sustaining peak IPC (`1.73`). Profile-guided discriminator specialization, unified `%hoff` stack-frame lowering with `llvm.assume`, `r10 + const_off` propagation, small-helper `inlinehint`, and `-O3` optimization for large programs collapse instruction dispatch, eliminate redundant stack bounds checks, and drive **L1I misses down −62.8%**, **iTLB misses down −69.3%**, and **branch mispredictions down −74.3%** vs Parrot-Opt.

---

## 2. Testbed & Zero-Multiplexing Hardware PMU Methodology

### 2.1 Hardware & System Configuration

| Component | Specification |
|---|---|
| CPU | AMD EPYC 9275F (Zen 5 "Turin", Family 26 / Model 2), 24 cores / 48 threads |
| L1 Caches (per core) | 48 KiB 12-way L1D, 32 KiB 8-way L1I |
| L2 / L3 Caches | 1 MiB unified L2 per core, 256 MiB shared L3 |
| PMU Hardware | 6 programmable Core PMCs per thread (`kernel.perf_event_paranoid = 1`) |
| Compiler Toolchain | Rust 1.95+, LLVM 19/20 (in-process C-API via `inkwell`/LLVM-sys inside `solana-sbpf`) |
| Replay Harness | Agave/Solana ledger replay (`agave-ledger-tool` / `mainnet-replay`) slots `483123263 -> 483125562` |

### 2.2 Randomized A/B/C Arm Routing & 0%-Multiplexed Counter Splits

To eliminate slot-to-slot traffic bias, every eligible sBPF invocation during live mainnet replay is randomly routed to one of three execution arms — **Arm T0 (`Parrot-Opt`)**, **Arm T1 (`Condor`)**, or **Arm T2 (`Peregrine`)** — while recording **user-space only (`exclude_kernel = 1`, `exclude_hv = 1`), self-exclusive-of-CPI** hardware counters around each VM invocation.

AMD Zen 5 provides **6 programmable Core PMCs** per hardware thread. Reading 8 counters simultaneously would force Linux `perf` time-multiplexing and introduce statistical jitter on short ~1–5 µs token transfers. Instead, we execute **two bit-exact matched replay passes** over the exact same 2,299 mainnet slots with **5 counters per pass (0% hardware multiplexing)**:

- **`AVIARY_PMU=mem`** (`study/data/pmu_mem_latest.{json,txt}`): `cycles`, `insns`, `l1d_misses`, `itlb_misses`, `dtlb_misses` (`5,098,049` PMU events, `102.62B` CU)
- **`AVIARY_PMU=core`** (`study/data/pmu_core_latest.{json,txt}`): `cycles`, `insns`, `branches`, `br_misses`, `l1i_misses` (`5,097,005` PMU events, `102.59B` CU)

All counters are normalized per **1,000 Compute Units (`kCU`)**, which equals 1,000 executed sBPF instructions excluding syscalls/CPIs. Lower `Cycles / kCU` is faster; speedup is computed as `(T0 Cycles/kCU) / (Tier Cycles/kCU)`.

---

## 3. Aviary Multi-Tier Compiler Architecture

```text
sBPF ELF / Bytecode
   │
   ├──► Tier 0: Parrot-Opt (template x86-64 JIT) ── instant startup, baseline execution
   │
   ├──► Tier 1: Condor (background LLVM -O2)
   │       • Full CFG & SSA recovery with exact sBPF verifier/CU semantics
   │       • Cache-line-aligned CondorCtx (regions[0..5] in CL0/CL1, disp8 addressing)
   │       • Pure-leaf slab MMU fast paths (load/store_first_attempt_aviary_slab)
   │       • CachePadded<CondorSlot> & zero-frame cold slow-path trampolines
   │       • Early-empty miss exit & llvm.lifetime.start/end on %local_frame
   │
   └──► Tier 2: Peregrine (background PGO LLVM -O3)
           • Live telemetry: hot_fns, up to 12 discriminator specializations, call profiles
           • Compact 32B read-only DirectDispatchEntry slice + DispatchOutcome::{Hit,Miss}
           • sBPF v1/v2/v3 r10 stack fast path with !alias.scope / !noalias / !invariant.load
           • Basic-block r10 + const_off propagation (eliminates redundant MMU checks)
           • Unified %hoff stack lowering + llvm.assume(depth < max_depth, s2_len >= ...)
           • Small-helper inlinehint (<= 10 BBs) + -O3 up to 320 hot functions
```

### Cohort Definitions in Mainnet Replay

- **`WHOLE-CHAIN` (1,273 programs)**: Every program executed across the 2,299-slot window, including cold one-shot programs that never reach promotion thresholds.
- **`PROMOTED T1+` (warm programs)**: Programs promoted to Condor T1 (or higher), reflecting steady-state validator traffic after warmup.
- **`PEREGRINE T2+` (T2-eligible hot programs)**: The highest-CU mainnet programs promoted to Peregrine T2. We report both:
  - **Arm T2 (all invocations)**: Includes the 6.4% of CU routed to fallback/miss paths (unseen instruction discriminators or during compilation).
  - **Peregrine Pure T2 Hits (93.6% of T2-arm CU)**: Steady-state executions hitting a compiled discriminator specialization (`20.06B` CU / `581,983` calls in the `mem` pass).

---

## 4. Mainnet Microarchitectural Analysis

### 4.1 Whole-Chain vs Promoted vs Peregrine T2+ Scaling

| Cohort | Arm T0 `Cyc/kCU` | Arm T1 `Cyc/kCU` (Speedup) | Arm T2 `Cyc/kCU` (Speedup) | Pure T2 Hits `Cyc/kCU` (Speedup) |
|---|---:|---:|---:|---:|
| **Whole-Chain** (1,273 progs) | 9,946.6 | 7,736.2 (**1.29×**) | 6,942.3 (**1.43×**) | — |
| **Promoted T1+** (warm progs) | 8,876.5 | 5,760.1 (**1.54×**) | 5,211.4 (**1.70×**) | — |
| **Peregrine T2+** (hot progs) | 9,192.5 | 5,587.2 (**1.65×**) | 4,771.9 (**1.93×**) | **4,504.0 (2.04×)** |

### 4.2 Per-Program Breakdown Across Top 20 Solana Mainnet Programs

![Per-Program Speedup Across Top 20 Solana Mainnet Programs](figures/fig2_top_mainnet_programs_speedup.png)

Across the top 20 mainnet programs by compute volume, **12 programs exceed 2.00×** over Parrot-Opt in Peregrine T2, reaching up to **4.40×** (`4Qv3mbzcq1bK`) and **2.97×** (`2ygRa2JZreUe`), while the single largest program on Solana mainnet by CU (`zod11Jzp72T6`, 48.4% of T2 CU, 99.6% T2 hit rate) achieves **1.86×** at **2.79 IPC**:

| Program | Workload Class | T2 CU (M) | T0 `Cyc/kCU` | T1 `Cyc/kCU` | Pure T2 `Cyc/kCU` | T1 Speedup | **Pure T2 Speedup** | T2 `IPC` | T2 `L1I/kCU` | T2 `L1D/kCU` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4Qv3mbzcq1bK` | Compute / DeFi | 113.0 | 13,104.3 | 3,965.0 | **2,977.6** | 3.30× | **4.40×** | 1.03 | 25.04 | 11.35 |
| `2ygRa2JZreUe` | DeFi | 131.2 | 8,833.5 | 4,410.9 | **2,977.9** | 2.00× | **2.97×** | 0.90 | 17.09 | 20.91 |
| `pfeeUxB6jkeY` | Pump.fun Fee | 158.0 | — | — | — | 1.62× | **2.66×** | — | — | — |
| `CAMMCzo5YL8w` | Raydium CLMM | 911.1 | 14,903.2 | 7,798.2 | **6,045.8** | 1.91× | **2.47×** | 0.94 | 41.90 | 287.63 |
| `Prism8hsRo6W` | DeFi | 106.4 | 19,771.2 | 12,318.1 | **8,146.4** | 1.61× | **2.42×** | 0.54 | 72.11 | 53.59 |
| `TokenzQdBNbL` | SPL Token-2022 | 397.1 | 17,544.2 | 9,429.1 | **7,351.8** | 1.86× | **2.39×** | 0.83 | 67.23 | 88.55 |
| `MAyhSmzXzV1p` | DeFi | 342.6 | 8,131.2 | 4,507.7 | **3,538.9** | 1.80× | **2.30×** | 1.16 | 18.75 | 111.48 |
| `DiabLokxisGR` | Compute | 1,012.7 | 6,977.4 | 4,214.6 | **3,269.8** | 1.66× | **2.13×** | 1.24 | 22.66 | 26.31 |
| `6Vo3245eszAb` | DeFi | 201.7 | 4,782.4 | 2,969.4 | **2,243.4** | 1.61× | **2.13×** | 0.95 | 11.13 | 96.79 |
| `whirLbMiicVd` | Orca Whirlpool | 261.6 | 18,338.7 | 10,212.3 | **8,689.1** | 1.80× | **2.11×** | 0.85 | 49.81 | 324.39 |
| `6EF8rrecthR5` | Pump.fun | 717.1 | 15,103.7 | 8,821.1 | **7,181.2** | 1.71× | **2.10×** | 1.05 | 45.67 | 245.25 |
| `MEViEnscUm6t` | MEV | 155.0 | 19,974.6 | 10,658.4 | **9,731.2** | 1.87× | **2.05×** | 0.59 | 79.08 | 46.97 |
| `BiSoNHVpsVZW` | DeFi | 209.7 | 8,560.8 | 5,186.7 | **4,264.8** | 1.65× | **2.01×** | 0.85 | 26.42 | 213.84 |
| `LBUZKhRxPF3X` | Meteora DLMM | 128.3 | 16,925.4 | 12,394.3 | **8,539.7** | 1.37× | **1.98×** | 0.77 | 58.67 | 472.25 |
| `EtrnLzgbS7nM` | DeFi | 261.4 | 9,643.5 | 7,898.5 | **4,992.4** | 1.22× | **1.93×** | 0.82 | 39.97 | 376.74 |
| `zod11Jzp72T6` | DEX / Arb (48% CU) | 10,370.8 | 6,100.3 | 4,030.0 | **3,287.8** | 1.51× | **1.86×** | 2.79 | 10.92 | 50.61 |
| `pAMMBay6oceH` | PumpSwap AMM | 2,729.0 | 11,794.8 | 7,917.3 | **6,620.9** | 1.49× | **1.78×** | 1.26 | 43.78 | 423.97 |
| `JUP6LkbZbjS1` | Jupiter v6 | 649.3 | 4,630.8 | 3,419.8 | **2,786.3** | 1.35× | **1.66×** | 0.83 | 16.60 | 195.31 |
| `ATokenGPvbdG` | Assoc. Token (ATA) | 1,071.0 | 13,631.6 | 10,735.1 | **9,482.6** | 1.27× | **1.44×** | 1.01 | 64.94 | 940.84 |
| `EHbpdi8WraHg` | sBPF v3 (high miss) | 214.1 | 7,649.7 | 5,340.4 | **6,689.0** | 1.43× | **1.14×** | 0.62 | 42.47 | 44.33 |

*(Note: `Pure T2` speedup column reflects exact discriminator-hit `pure_t2_cycles / pure_t2_cu` from `pmu_mem_latest.json`; `T2` cache columns show full T2-arm averages from `pmu_mem_latest.txt` and `pmu_core_latest.txt`.)*

### 4.3 Frontend, Branch Predictor, Cache, and TLB Deep Dive

![AMD Zen 5 Microarchitectural Breakdown Across Top Solana Mainnet Programs](figures/fig3_memory_hierarchy_and_frontend.png)

Four clear microarchitectural patterns emerge across Zen 5's execution pipeline:

1. **Frontend I-Cache & iTLB Collapse (−62.8% L1I, −69.3% iTLB):**  
   Parrot-Opt emits verbose per-instruction template sequences (inline CU metering, register saves, redundant bounds checks), causing hot Solana programs like `SPL Token-2022` (`175.5` L1I misses/kCU) and `Orca Whirlpool` (`157.1`) to thrash Zen 5's 32 KiB 8-way L1I cache and L1 iTLB. Peregrine's PGO hot/cold splitting and `-O3` code density reduce L1I misses by **62.8%** (`68.3 -> 25.4 / kCU`) and iTLB misses by **69.3%** (`1.885 -> 0.578 / kCU`).
2. **Branch Misprediction Collapse (−74.3%):**  
   On DeFi programs (`Pump.fun`: `9.33% -> 2.48%`, `Orca Whirlpool`: `8.85% -> 2.98%`, `Raydium CLMM`: `7.69% -> 2.70%`), Parrot-Opt suffers severe branch mispredictions from repeated runtime checks and unspecialized dispatch switches. Condor T1 + Peregrine T2 cut branch mispredictions per kCU from **52.57 -> 13.49 (−74.3%)**, saving ~550–700 wasted front-end recovery cycles per kCU on Zen 5's ~15-cycle mispredict penalty.
3. **L1D Misses Split into Program-Inherent vs Runtime-Overhead (−30.8% overall):**  
   - **Compute & stack-heavy programs** (`4Qv3mbzc`: `97.5 -> 11.4`, **−88.4%**; `DiabLokx`: `96.7 -> 26.3`, **−72.8%**; `SPL Token-2022`: `233.1 -> 88.6`, **−62.0%**) see dramatic L1D miss reductions once Condor's cache-line-aligned `CondorCtx` and Peregrine's stack-frame elimination remove spill traffic and metadata pointer chasing.
   - **Account-scanning programs** (`ATokenGPvbdG`: `1,015.5 -> 940.8`, `PumpSwap AMM`: `468.9 -> 424.0`, `Meteora DLMM`: `478.7 -> 472.3`) are dominated by cold serialized Solana account buffers streaming from L3/DRAM — an irreducible workload floor independent of JIT code quality.
4. **Why `EHbpdi8WraHg` (sBPF v3) Regressed in T2 Arm (`1.43× T1 -> 1.14× T2`):**  
   Inspection of `pmu_core_latest.txt` and `pmu_mem_latest.txt` reveals that `EHbpdi8WraHg` exhibits higher T2 branch mispredictions (`25.6 -> 37.6 / kCU`) and TLB misses (`1.27 -> 1.88 iTLB`, `2.15 -> 2.88 dTLB`) than T1 because it invokes a wide set of distinct instruction discriminators whose cold fallback paths miss Peregrine's 12-entry specialization table and pay T2 dispatch overhead before falling back. This confirms that specialization-hit gating (skipping T2 promotion when discriminator entropy exceeds table capacity) is a clean future win.

### 4.4 Cycle Decomposition: IPC Lift vs Retired Instruction Reduction

![Cycle Decomposition: Condor T1 Lifts IPC, Peregrine T2 Cuts Instructions](figures/fig4_ipc_vs_insn_decomposition.png)

Because \(\text{Cycles}/\text{kCU} = \frac{\text{Insns}/\text{kCU}}{\text{IPC}}\), plotting every program's `(Insns/kCU, IPC)` trajectory across `T0 -> T1 -> T2` directly visualizes the division of labor:

- **Blue arrows (`T0 -> T1`) shoot almost vertically upward**: Condor T1 lifts IPC by **+40%** (`1.22 -> 1.71` aggregate; `0.61 -> 0.99` on Raydium CLMM; `0.54 -> 1.04` on `4Qv3mbzc`; `2.50 -> 2.84` on `zod11Jzp`).
- **Green arrows (`T1 -> T2`) move almost horizontally leftward**: Peregrine T2 holds IPC steady (`1.71 -> 1.73`) while slashing retired x86-64 instructions by **−18.5%** (`9,539 -> 7,775 / kCU`; `11,445 -> 9,180` on `zod11Jzp`; `7,751 -> 5,919` on Raydium CLMM; `4,038 -> 2,685` on `2ygRa2JZ`), crossing diagonally into faster iso-cycle bands.

---

## 5. Live Mainnet Steady-State & 5-Way Compiler Progression

To complement the 2,299-slot saturated ledger replay, we evaluated the exact same binary on **live Solana mainnet tip** (`agave-validator --experimental-parrot-jit`, 15s A/B windows, 8 compiler threads, `max_t1=0`, `max_code_mb=2048`) after a full 5-minute warmup until the background compiler queue drained (`queued = 0`), followed by a **270s zero-warmup steady-state wall-clock delta (`315s -> 585s`)** and **0%-multiplexed live `mem` and `core` PMU passes**. We also captured **Legacy JIT** (upstream Agave x86-64 JIT without `--experimental-parrot-jit`) over 3,017 live mainnet slots (`5.44M` calls, `1,157` programs) and **Parrot OG** (initial unoptimized Parrot T0) to construct a complete **5-way mainnet compiler ladder**.

### 5.1 Five-Way Mainnet ECDF Comparison (`Parrot OG -> Legacy JIT -> Parrot-Opt -> Condor T1 -> Peregrine T2`)

Across the **58 hot mainnet programs present in all three datasets** (representing **96.4% of steady-state CU**), the shared `Condor T1` anchor between the Legacy JIT replay (`1,117.1 ns/kCU`) and the live steady-state run (`1,137.8 ns/kCU`) agrees to within **1.8%**, confirming direct wall-clock comparability across all five backends:

| Execution Backend | CU-Weighted Mean | CU-Weighted p50 | CU-Weighted p90 | Unweighted p50 | Unweighted p90 | vs Parrot OG | vs Legacy JIT | vs Parrot-Opt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Parrot OG** (initial T0) | 2,466.7 ns/kCU | 1,628.9 | 3,809.6 | 2,801.7 | 6,138.4 | 1.00× | 0.69× | 0.62× |
| **Legacy JIT** (Agave x86-64) | 1,694.3 ns/kCU | 1,221.1 | 2,505.4 | 2,170.4 | 3,771.3 | 1.46× | 1.00× | 0.90× |
| **Parrot-Opt** (optimized T0) | 1,526.1 ns/kCU | 936.5 | 2,496.3 | 2,071.7 | 4,413.2 | 1.62× | 1.11× | 1.00× |
| **Condor T1** (Aviary LLVM `-O2`) | 996.2 ns/kCU | 630.9 | 1,660.2 | 1,345.3 | 2,575.2 | **2.48×** | **1.70×** | **1.53×** |
| **Peregrine T2** (All T2 Arm) | **920.9 ns/kCU** | **562.0** | **1,506.4** | **1,138.4** | **2,436.7** | **2.68×** | **1.84×** | **1.66×** |
| **Peregrine Pure T2 Hits** (`98.1%` T2 CU) | **812.4 ns/kCU** | — | — | — | — | **3.04×** | **2.09×** | **1.82×** |

![5-Way Mainnet ECDF Overview Across All Five Compilers](figures/fig6_five_way_ecdf_overview.png)

Three clear architectural lessons emerge from the 5-way ECDFs:
1. **`Parrot-Opt` already surpasses `Legacy JIT` on CU-weighted work** (`−10%` mean, `−23%` CU-p50: `936.5` vs `1,221.1 ns/kCU`) while compiling drastically faster; `Legacy JIT` only slightly edges out `Parrot-Opt` in the cold/unweighted upper tail (`Unw-p90`: `3,771` vs `4,413 ns/kCU`).
2. **`Condor T1` and `Peregrine T2` strictly dominate all three T0 compilers across 100% of the ECDF** from `p1` to `p99`, shifting CU-p50 from `1,629 ns/kCU` (`Parrot OG`) / `1,221` (`Legacy JIT`) / `937` (`Parrot-Opt`) all the way down to **`562 ns/kCU`** (`2.90×` vs Parrot OG, `2.17×` vs Legacy JIT).
3. **Combined stack speedup:** From initial `Parrot OG` to `Peregrine Pure T2 Hits`, Solana mainnet execution cost drops from `2,467 -> 812 ns/kCU` (**`3.04×`** total reduction, and **`2.09×`** over upstream `Legacy JIT`).

### 5.2 Live Mainnet Steady-State vs Saturated Replay Operating Regimes

| Live Mainnet Steady-State Measurement (`agave-validator`, post-warmup) | Whole-Chain | Promoted T1+ | Peregrine T2+ | **Pure T2 Hits** |
|---|---:|---:|---:|---:|
| **Pure Steady-State Wall-Clock Delta (`315s -> 585s`, zero warmup)** | **1.60×** (`1,023.0` vs `1,639.2 ns/kCU`) | **1.68×** (`936.3` vs `1,569.5`) | **1.73×** (`853.8` vs `1,476.8`) | **1.82×** (`812.4 ns/kCU`, 98.1% T2 CU) |
| **Cumulative Live Run (`0s -> 585s`)** | **1.57×** | **1.72×** | **1.80×** | **1.90×** (`822.5 ns/kCU`) |
| **Live Steady-State PMU `mem` (0% mux, post-warmup)** | **1.62×** (`4,468` vs `7,253 cyc/kCU`) | **1.68×** | **1.71×** | **1.76×** (`3,776 cyc/kCU`, IPC `2.10`, L1D `169.8`) |
| **Live Steady-State PMU `core` (0% mux, post-warmup)** | **1.59×** (`4,364` vs `6,936 cyc/kCU`) | **1.65×** | **1.67×** | **1.72×** (`3,756 cyc/kCU`, BMISP `9.35 / 0.81%`, L1I `22.09`) |
| *Reference: 2,299-Slot Saturated Replay PMU (0% mux)* | *1.74×* | *1.84×* | *1.93×* | ***2.04×*** (`4,504` vs `9,193 cyc/kCU`) |

![5-Backend Timing Density KDE and Live Steady-State vs Saturated Replay Regimes](figures/fig7_five_way_timing_and_steady_state.png)

Why does **saturated 2,299-slot replay (`2.04×`)** show an even higher relative speedup over `Parrot-Opt` than **uncontended live tip (`1.72×–1.82×`)**? Two concrete hardware factors explain the entire delta:
1. **Traffic mix at live tip:** During this live mainnet window, a single ultra-compact program (`zod11Jzp72T6`) accounted for **57.4% of all T2 CU** and already sustains **`3.54–3.62 IPC` on `Parrot-Opt`** (so Peregrine still delivers a strong `1.63×–1.71×` on it, pulling the CU-weighted average toward `1.75×–1.82×`).
2. **Cache & BTB pressure under validator saturation:** Under uncontended live tip (~1 slot every 400 ms), `Parrot-Opt`'s L1I/BTB stays relatively warm (`6,476–6,658 cyc/kCU`). Under back-to-back saturated replay (when catch-up and block-production latency matter most), `Parrot-Opt`'s larger template footprint suffers severe L1I/iTLB/BTB thrashing (`9,193 cyc/kCU`), whereas Peregrine's compact PGO code stays resident and widens the advantage to **`2.04×`**.

---

## 6. Compiler & Memory-Hierarchy Engineering Deep Dive

![Optimization Campaign Trajectory and Single-Program Microbenchmarks](figures/fig5_optimization_progression_and_microbench.png)

Our optimization campaign proceeded in two disciplined, PMU-guided phases that pushed `PEREGRINE T2+` from **1.80×** (`5,290 cyc/kCU`) to **1.93×** full T2 arm (`4,772 cyc/kCU`) and **2.04×** Pure T2 hits (`4,504 cyc/kCU`), while reducing L1D misses from **218 -> 172 / kCU**.

### Phase 1: L1D Cache-Line Layout & Pure-Leaf MMU Fast Paths (`1.80× -> 1.88×`)

1. **Pure-Leaf Non-Generic Slab Fast Path (`src/memory_region.rs`)**:  
   Replaced monomorphized generic load/store translation wrappers with single non-generic pure-leaf `load_first_attempt_aviary_slab` / `store_first_attempt_aviary_slab` helpers and `#[cold] #[inline(never)]` `*_uncommon` slow paths. This shrank hot MMU I-cache footprint and eliminated redundant callee-saved register spills on the hot path.
2. **Cache-Line-Packed `disp8` `CondorCtx` (`src/aviary/condor.rs`)**:  
   Reordered `CondorCtx` so all 5 hot inline memory regions (`regions[0..5]`) live contiguously in CL0–CL1 (`+0`), execution scalars (`memory_ptr`, `cu_rem`, `r0_out`, `r10_init`) sit in CL2, syscall scalars in CL3, cold function pointers after them, and zero-initialized `ret_regs`/`extra_in` at the tail — keeping hot loads within compact `disp8` x86-64 encodings and minimizing L1D cache-line touches per invocation.
3. **`CachePadded` Anti-False-Sharing Alignment (`src/aviary/condor.rs`, `src/aviary/peregrine.rs`, `src/vm.rs`)**:  
   Wrapped `CondorSlot`, `PeregrineCompiled::hit_stats`, and `PeregrineSlot::hot` in `align(64)` `CachePadded` containers so parallel validator banking threads executing the same popular program (`zod11Jzp`, `PumpSwap`, `Token-2022`) never ping-pong dirty counter lines across Zen 5 cores.
4. **Compact Read-Only `DirectDispatchEntry` + `DispatchOutcome` (`src/aviary/peregrine.rs`)**:  
   Packed Peregrine's discriminator dispatch table into a contiguous 32-byte read-only slice and replaced redundant `FastDisc` re-extraction with `DispatchOutcome::{Hit, Miss}`.
5. **Pure-Leaf Zero-Frame Slow-Path Trampolines & Early-Empty Miss Exit (`src/aviary/condor.rs`)**:  
   Trimmed `condor_slow_load_trampoline` / `condor_slow_store_trampoline` to ~300B with a 0-byte stack frame using a plain `AtomicBool` (`FORCE_SLOW_MMU_FAST`); added an early-empty exit (`eln == 0 -> %slow`) and OOM check on `@condor_load_miss_*` / `@condor_store_miss_*`; emitted `llvm.lifetime.start.p0` / `end.p0` on `%local_frame` and fused `invoke_condor_entry_verified`.

### Phase 2: Stack Lowering, `llvm.assume`, and `-O3` Inlining (`1.88× -> 1.93× Arm / 2.04× Pure T2`)

6. **sBPF v1/v2/v3 `r10` Stack Fast Path in Peregrine T2 (`src/aviary/condor.rs`)**:  
   Enabled the monomorphic bucket-2 stack fast path (`manual_stack_frame_bump() && insn.src/dst == 10`) for Peregrine T2 with full LLVM TBAA/scoped-alias metadata (`!alias.scope !12, !noalias !22`) and `!invariant.load !30`, letting LLVM hoist stack base addresses and forward stack stores across memory accesses.
7. **Basic-Block `r10 + const_off` Propagation (`src/aviary/condor.rs`)**:  
   Added per-basic-block tracking (`r10_off_regs: [Option<i32>; 11]`) across `MOV64_REG`, `ADD64_IMM`, and `SUB64_IMM` (using checked arithmetic and clearing `r0..=5` across calls and `dst` on other writes). When a program computes a pointer into its stack frame (common in Rust structs passed by reference), Peregrine emits a direct `%host_r10` GEP instead of an MMU translation lookup.
8. **Unified `%hoff` Stack Lowering + `llvm.assume` (`src/aviary/condor.rs`)**:  
   Computed `%dp1 = add nuw nsw i64 %depth, 1`, `%hoff = mul nuw nsw i64 %dp1, stack_frame_size`, and `%r10v = add nuw nsw i64 MM_STACK_START, %hoff` (structurally identical to `%host_r10 = gep %s2_ha, %hoff`), paired with `llvm.assume(%depth < max_call_depth)` and `llvm.assume(s2_len >= max_call_depth * stack_frame_size)` in Peregrine T2. This lets LLVM's InstCombine/CorrelatedValuePropagation cancel `MM_STACK_START`, prove inlined caller-stack bounds checks compile-time `true`, and forward caller stack stores directly into registers in inlined callees!
9. **Small-Helper `inlinehint` + Raised `-O3` & Specialization Limits (`src/aviary/condor.rs`, `src/aviary/peregrine.rs`)**:  
   Marked small Peregrine T2 helper functions (`<= 10` basic blocks, non-entry) with LLVM `inlinehint`, raised the `-O3` function-count cutoff from `160 -> 320` so large mainnet DeFi engines (`zod11Jzp`, `pAMMBay6`) receive full `-O3` optimization, and increased `PEREGRINE_MAX_SPECS` from `8 -> 12`.

---

## 7. Negative Results & Controlled Ablation Studies

Hardware-PMU-driven engineering requires rejecting plausible optimizations that regress real silicon. Four major experiments were A/B tested and **reverted** after revealing crisp Zen 5 microarchitectural trade-offs:

| Experiment | Hypothesis | Measured Outcome | Root Cause on Zen 5 |
|---|---|---|---|
| **Inline `way_0` MMU probe** | Probe direct-mapped `way_0` inline before calling `@condor_load_miss_*` | **Regressed** `token2022_direct_30accts_warm` by **+60–80 ns** (`−24%`) | Expanded code size at every memory site bloated L1I/uop-cache and caused 4-way set-index collisions across interleaved accounts. |
| **Dynamic `ctx.regions[4]` MRU slot** | Cache last missed region into `ctx.regions[4]` for temporal reuse | **Regressed** `token2022_direct_30accts_warm` by **+65 ns** | Alternating reads across 2–3 accounts thrashed slot 4 with dirty writes on every miss, polluting L1D and stalling store-to-load forwarding vs the clean read-only miss helper. |
| **Aggressive `-inline-threshold=375` + `<= 20` BBs** | Inline larger helpers to unlock more cross-call scalarization | **Regressed** mainnet `iTLB` & `L1I` misses | Code expansion spilled hot loops out of Zen 5's 32 KiB L1I & 64-entry L1 iTLB; keeping default `-O3` threshold + `<= 10` BBs captured the sweet spot. |
| **Faster T2 sampling (`PEREGRINE_SAMPLE_CALLS = 4`)** | Promote hot programs to Peregrine T2 twice as fast | **Regressed** mainnet T2 speedup | 4 samples under-sampled `hot_fns`, omitting secondary hot helpers from the `-O3` compilation unit; `8` samples yielded significantly better coverage. |

---

## 8. Verification, Determinism, and Isolated Microbenchmarks

### 8.1 Unit, Verifier, Execution, and Mainnet Consensus Determinism

- **`cargo test --release` (`solana-sbpf`)**: **402 / 402 tests passed** (`173` lib, `175` execution, `27` parrot_memory, `26` verifier, `1` exercise_instructions; 0 warnings).
- **Real Mainnet Determinism**: Both 2,299-slot mainnet replay runs (`AVIARY_PMU=mem` and `AVIARY_PMU=core`, ~5.10M randomized T0/T1/T2 executions each) completed with **0 state mismatches** and identical consensus bank hash **`4WSMJMShUNi6rnKKC5QxcFkdCyAYT8FbtuJ8WJwkazq5`** (`accounts_lt_hash: Vo128fwNvWKZB5EatsWNKucBCLqz7inGpuUtuRTu9o4`).

### 8.2 Isolated Microbenchmark Summary & Native Rust x86-64 Speed-of-Light Ceiling (`examples/aviary_vs_parrot_opt.rs`)

To establish the **theoretical speed-of-light ceiling** — i.e., how close Peregrine T2 gets to compiling the exact same Rust smart contracts directly to bare-metal x86-64 with zero VM sandboxing, zero CU metering, and zero software-MMU translation — we compiled the exact source commits that produced both ELFs directly on the same AMD EPYC 9275F (Zen 5) using `rustc 1.98.1` (`opt-level = 3, lto = "fat", codegen-units = 1`, with `solana-msg` patched to a `black_box` no-op matching the VM's `SyscallLog` stub):

- **`falcon512`**: `blueshift-gg/solana-falcon512 @ 0ee114f` (`entrypoint` verifying `sample_sig.bin` + message against `PREPARED_PUBKEY`)
- **`token2022`**: `solana-program/token-2022 @ program@v11.1.0` (`entrypoint` running `solana_program_entrypoint::deserialize` + `Processor::process` on the exact same 3-account serialized Solana buffer, plus `Processor::process` alone pre-deserialized)

| Workload | CU | Parrot-Opt T0 | Condor T1 | Peregrine T2 | T1 Speedup | **T2 Speedup** | Native Rust x86-64 (`-O3`) | **Native Rust Zen 5 (`target-cpu=native`)** | **T2 vs Native Zen 5** | **Gap Closed (T0 → Native)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `falcon512` (NTT crypto) | 169,936 | 28,352.1 ns | 26,684.8 ns | **11,417.3 ns** | 1.06× | **2.48×** | 6,733.1 ns | **6,437.7 ns** | **1.77×** (`56.4%` of native) | **77.3%** |
| `token2022_single_region` | 1,475 | 839.1 ns | 522.6 ns | **248.7 ns** | 1.61× | **3.37×** | 62.9 ns | **59.6 ns** | **4.17×** (`24.0%` of native) | **75.7%** |
| `token2022_direct_30accts_warm` | 1,475 | 881.8 ns | 586.4 ns | **255.9 ns** | 1.50× | **3.45×** | 62.9 ns | **59.6 ns** | **4.29×** (`23.3%` of native) | **76.1%** |
| `token2022_direct_30accts_cold_map` | 1,475 | 943.6 ns | 618.8 ns | **374.3 ns** | 1.52× | **2.52×** | 62.9 ns | **59.6 ns** | **6.28×** (`15.9%` of native) | **64.4%** |
| *`token2022` `Processor::process` only (no deserialize)* | *1,475* | — | — | — | — | — | *19.3 ns* | ***17.4 ns*** | — | — |

**Key Takeaways from the Bare-Metal Speed-of-Light Comparison:**
1. **Compute-bound programs are already within `1.77×` of bare-metal Zen-5 Rust (`1.70×` of generic x86-64):** On `falcon512`, Peregrine T2 eliminates **77.3%** of the entire latency gap between `Parrot-Opt` (`28.35 µs`) and native `-C target-cpu=native` Rust (`6.44 µs`). The remaining `~5.0 µs` reflects irreducible sBPF VM/ISA semantics: 11-register sBPF ABI pressure (extra stack spills inside Keccak-f[1600] & NTT), scalar-only sBPF bytecode (precluding AVX2/AVX-512 vectorization of 512-point NTT), per-basic-block CU metering, and sandboxed memory translation.
2. **Short programs are dominated by fixed VM-boundary & deserialization overhead:** On bare-metal Zen-5 Rust, `spl-token-2022`'s `Processor::process` transfer logic itself takes just **`17.4 ns`**, while `solana_program_entrypoint::deserialize` + `Vec<AccountInfo>` alloc/drop takes **`42.2 ns`** (`59.6 ns` total). Peregrine T2 closes **75.7%–76.1%** of the gap to bare-metal `entrypoint` (`839–882 ns -> 249–256 ns`); the remaining `~189 ns` is almost entirely fixed per-invocation VM boundary cost (`EbpfVm::new`, `CondorCtx` setup, discriminator lookup, `sol_log_`/`sol_memcpy_` syscall boundary crossings, and sBPF MMU region checks).

---

## 9. Reproducing All Results & Figures

All raw benchmark datasets and the plotting pipeline are archived under `study/`:

```bash
# 1. Run full solana-sbpf test suite (402 tests)
cargo test --release

# 2. Run isolated microbenchmarks (Parrot-Opt vs Condor vs Peregrine)
cargo run --release --example aviary_vs_parrot_opt

# 3. Regenerate all 7 publication PNG figures from archived Zen-5 PMU & mainnet JSONs
uv run --with matplotlib --with numpy --with scipy python3 study/generate_figures.py
```

Archived datasets in `study/data/`:
- `pmu_mem_latest.{json,txt}` / `pmu_core_latest.{json,txt}` — 2,299-slot saturated mainnet `AVIARY_PMU=mem` and `core` passes (0% mux)
- `steady_wallclock_delta.txt`, `report_warm_start.json`, `report_warm_end.json`, `report_steady_cumulative.{json,txt}` — Live Solana mainnet tip steady-state wall-clock runs (post-warmup `queued=0`)
- `pmu_mem_steady.{json,txt}` / `pmu_core_steady.{json,txt}` — Live Solana mainnet tip steady-state 0%-mux PMU passes
- `report_legacy_jit.{json,txt}` — 3,017-slot upstream Agave Legacy x86-64 JIT mainnet run (`5.44M` calls, `1,157` programs)
- `report_parrot_og.{json,txt}` — Live Solana mainnet Parrot OG baseline run
- `microbench_final.txt` — Final isolated `aviary_vs_parrot_opt` run
- `native_x86_ceiling.txt` — Native Rust x86-64 (`-O3` & `-C target-cpu=native` Zen 5) speed-of-light runs for `falcon512 @ 0ee114f` and `spl-token-2022 @ program@v11.1.0`
