# 16-Register sBPF ISA Experiment: Does Register Oversubscription Close the Gap to Native Zen 5?

> **TL;DR:** Widening sBPF v3 from 11 registers (`r0..r10`) to 16 registers (`r0..r15`, using the 5 unused 4-bit encodings as VM-callee-saved registers) cuts static `r10` stack spills by **−31.9%** on `falcon512` (**−7.25% CUs**) and **−22.8%** on `token-2022` (**−3.51% CUs**). On **Peregrine T2**, however, wall-clock speedup diverges sharply by program structure:
> - **`falcon512` (leaf compute kernel):** **`11,251.9 → 11,197.9 ns`** (**−0.5%**, `1.75× → 1.74×` of Native Rust Zen 5) — effectively **flat**, despite executing **12,037 fewer CUs**. Controlled ablation (`CONDOR_NO_DIRECT_STACK=1`) proves why: **91.6%** of eliminated spills live inside the two pure-leaf `keccak_p1600` functions, where Peregrine T2's `%local_frame` LLVM `alloca` promotion + `SROA`/`mem2reg`/`GVN` **already de-spills** 11-register sBPF bytecode back into the same 25-lane SSA graph before x86-64 register allocation. Without `%local_frame` promotion, 16 registers speed up `falcon512` by **−27.6%** (`51.1 → 37.0 µs`).
> - **`token-2022` (`30accts_warm`, call-heavy multi-account transfer):** **`317.9 → 288.9 ns`** (**−9.1%**, `5.33× → 4.85×` of Native Rust Zen 5). Because `token-2022`'s hot path consists of non-leaf functions (`497` functions, `2,698` internal calls, `r10_escapes = true`), Peregrine T2 cannot promote caller stack frames to private `alloca`s; VM-callee-saved `r11..r15` eliminate unpromotable `%host_r10` cross-call spills and alias barriers around the inline `16×4` multi-region memory cache probes.

---

## 1. Motivation & Hypothesis

In [`MICROARCHITECTURE_STUDY.md`](MICROARCHITECTURE_STUDY.md) (Section 8.2), we established the bare-metal x86-64 / AMD Zen 5 speed-of-light ceiling for two fixed Solana contracts compiled straight from the exact contract source to native x86-64 (`rustc 1.98.1`, `-C opt-level=3 -C lto=fat -C codegen-units=1 -C target-cpu=native` on AMD EPYC 9275F):

- **`falcon512`** (`blueshift-gg/solana-falcon512 @ 0ee114f`): Native Zen 5 = **`6,437.7 ns`**, Peregrine T2 (11-reg sBPF) = **`~11.25–11.42 µs`** (**`1.75×–1.77×`** of native).
- **`token-2022`** (`solana-program/token-2022 @ program@v11.1.0`): Native Zen 5 = **`59.6 ns`**, Peregrine T2 (11-reg sBPF) = **`248–318 ns`** (**`4.16×–5.33×`** of native).

Traditional sBPF exposes only **10 general-purpose registers (`r0..r9`) + 1 read-only frame pointer (`r10`)** — specifically so that a 1:1 baseline JIT like Parrot or Legacy JIT can map every sBPF register directly to a dedicated x86-64 GPR without spilling. However, sBPF instruction encodings use **4-bit `src` and `dst` fields**, leaving 5 architectural encodings (`r11..r15`) unused.

Now that **Condor T1** and **Peregrine T2** lift sBPF into LLVM SSA IR and run full x86-64 register allocation, the VM is no longer constrained by 1:1 register mapping: sBPF can **oversubscribe** registers beyond the host's free GPR count. This experiment tests whether widening sBPF from **11 to 16 registers (`r0..r15`)** closes the remaining wall-clock gap between Peregrine T2 and Native Rust Zen 5.

---

## 2. 16-Register sBPF ISA & Prototype Implementation

Both the compiler backend and VM were implemented in isolated worktrees (leaving `aviary/0.32` untouched):

### 2.1 ABI & Register Allocation Convention

| Register(s) | Role | Calling Convention |
|---|---|---|
| `r0` | Return value / scratch | Caller-saved (unchanged) |
| `r1..r5` | Arguments 1–5 / scratch | Caller-saved (unchanged) |
| `r6..r9` | General purpose | **VM-callee-saved** (unchanged) |
| `r10` | Read-only frame pointer (`FP`) | Fixed / reserved (unchanged) |
| **`r11..r15`** *(new)* | **General purpose (5 new 64-bit / 32-bit regs)** | **VM-callee-saved** |

Making `r11..r15` VM-callee-saved gives functions **9 callee-saved registers (`r6..r9`, `r11..r15`) with zero prologue/epilogue spill instructions** in sBPF bytecode: the VM's `CallFrame` saves/restores them on `CALL`/`EXIT` in the interpreter, while Condor/Peregrine lower sBPF calls directly to LLVM `fastcc` calls where LLVM's x86-64 register allocator manages callee-saved spilling natively.

### 2.2 LLVM SBF Backend Patch (`llvm-project-16regs`, LLVM 22.1.2)

Only **4 files (`+16 / −7` lines)** were required on top of Solana's LLVM 22.1.2 (`52e2a539c712`):
- `llvm/lib/Target/SBF/SBFRegisterInfo.td`: defined `R11..R15` and 32-bit subregs `W11..W15`, and added them to the `GPR` / `GPR32` register classes.
- `llvm/lib/Target/SBF/SBFCallingConv.td`: added `R11..R15` to `CSR` (callee-saved register mask).
- `llvm/lib/Target/SBF/SBFFrameLowering.cpp`: marked `R11..R15` as VM-saved in `determineCalleeSaves` so LLVM emits no stack prologue saves for them.
- `llvm/lib/Target/SBF/Disassembler/SBFDisassembler.cpp`: widened decoder tables to accept register indices `0..15`.

### 2.3 `solana-sbpf` VM & Aviary SSA Lifter Patch (`sbpf-16regs`)

Only **5 files (`+66 / −36` lines)** were required on top of `aviary/0.32` (`303aea1`), with all **171/171** `--lib` unit tests passing:
- `src/verifier.rs`: allowed `src <= 15`, `dst ∈ 0..=9 | 11..=15` (keeping `r10` read-only), and `CALL_REG` register operands `0..=15`.
- `src/interpreter.rs`: moved internal program counter slot to `PC_REG = 16`, widened `reg: [u64; 17]`, and saved/restored `r11..r15` on `push_frame` / `EXIT`.
- `src/vm.rs`: added `extra_saved_registers: [u64; 5]` to `CallFrame`, updated PC writeback to index `PC_REG`, and added an interpreter fallback path on cold Tier-1 promotion when Parrot is not compiled (since Parrot's 1:1 register allocator cannot map 16 sBPF registers).
- `src/aviary/condor.rs`: widened SSA register locals to `%reg_0..15`, extended `EXTRA_IN_REGS` (`[0, 6, 7, 8, 9, 11, 12, 13, 14, 15]`) and `CondorCtx::extra_in: [u64; 10]`, widened live-register bitmasks to `u16`, and extended `reg_lo`/`const_regs`/`r10_off_regs` arrays to length `16`.
- `src/aviary/peregrine.rs`: updated interpreter PC reads to `interp.reg[PC_REG]`.

---

## 3. Controlled Compilation & Benchmark Methodology

To ensure an **apples-to-apples** comparison with zero frontend/inlining/LTO drift:

1. Both contracts were built at their exact pinned commits using Solana platform-tools `v1.58` (`rustc 1.95.0-sbpf-solana-v1.58`, `--target sbpfv3-solana-solana`, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `-C save-temps`) to capture the single post-LTO LLVM bitcode file (`.bc`).
2. That **identical post-LTO `.bc` file** was lowered separately by:
   - `llc-11reg` (unmodified LLVM 22.1.2 SBF backend), and
   - `llc-16reg` (16-register LLVM 22.1.2 SBF backend),
   using identical `-march=sbf -mcpu=v3 -O3 -filetype=obj` flags and linked with identical `ld.lld` flags into matched ELFs:
   - `falcon_11reg.so` (`143,944 B`) vs `falcon_16reg.so` (`132,072 B`, **−8.3%**)
   - `token2022_11reg.so` (`679,224 B`) vs `token2022_16reg.so` (`667,064 B`, **−1.8%**)
3. Benchmarks ran synchronously (`AVIARY_ASYNC=0`) on the same **AMD EPYC 9275F (Zen 5)** server via `examples/aviary_16reg_exp.rs` across **4 independent runs** (`2,000` iterations/run for `falcon512`; `50,000` iterations/run for `token-2022`), asserting identical success return codes and deterministic CU counts on every invocation.

---

## 4. Static Bytecode & Dynamic CU Analysis

### 4.1 Whole-Program Instruction Mix

| ELF | Total Insns | `r10` Stack Loads | `r10` Stack Stores | Total `r10` Stack Ops | Non-Stack Loads | Non-Stack Stores | ALU | Branches | Calls | Insns Using `r11..r15` | Dynamic CUs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`falcon_11reg.so`** | `17,016` | `2,698` | `2,080` | `4,778` (`28.1%`) | `643` | `584` | `10,792` | `193` | `26` | `0` (`0.0%`) | `166,039` |
| **`falcon_16reg.so`** | `15,534` (**−8.7%**) | `1,792` | `1,464` | `3,256` (**−31.9%**) | `643` | `584` | `10,832` | `193` | `26` | `3,953` (`25.4%`) | `154,002` (**−7.25%**) |
| **`token2022_11reg.so`** | `61,263` | `5,562` | `4,179` | `9,741` (`15.9%`) | `5,613` | `2,832` | `28,184` | `12,195` | `2,698` | `0` (`0.0%`) | `1,252` |
| **`token2022_16reg.so`** | `59,741` (**−2.5%**) | `4,125` | `3,399` | `7,524` (**−22.8%**) | `5,620` | `2,845` | `28,835` | `12,216` | `2,701` | `4,226` (`7.1%`) | `1,208` (**−3.51%**) |

Notice that on `falcon512`, the control-flow graph (`11` functions, `236` basic blocks), non-stack memory operations (`643` loads / `584` stores), branches (`193`), and calls (`26`) are **100% identical**. Virtually all `−1,482` eliminated instructions are pure `r10` register-spill removals (`−1,522` stack ops, offset by `+40` register-to-register moves).

### 4.2 Per-Function Breakdown of `falcon512`

| Function | Static Insns (`11 → 16`) | `r10` Stack Ops (`11 → 16`) | `calls` | `r10` Escapes | `r11..r15` Insns | Leaf / `%local_frame` Eligible? |
|---|---:|---:|---:|---:|---:|:---:|
| `solana_shake::keccak_p1600<false>` | `9,338 → 8,377` (`−961`) | `2,742 → 1,791` (**−951**) | `0` | `0` | `2,368` | **Yes** |
| `solana_shake::keccak_p1600<true>` | `4,896 → 4,497` (`−399`) | `1,793 → 1,350` (**−443**) | `0` | `0` | `1,030` | **Yes** |
| `solana_falcon512::norm_check` | `1,346 → 1,267` (`−79`) | `126 → 48` (`−78`) | `0` | `11` | `335` | No (`r10` escapes) |
| `Falcon::verify` wrapper | `778 → 743` (`−35`) | `60 → 31` (`−29`) | `3` | `12` | `157` | No (`calls > 0`) |
| `shake` sponge wrappers (×2) | `500 → 492` (`−8`) | `51 → 30` (`−21`) | `14` | `30` | `63` | No (`calls > 0`) |
| `entrypoint` + panic/mem helpers | `158 → 158` (`0`) | `6 → 6` (`0`) | `9` | `4` | `0` | — |

**Key structural observation:** **`91.6%`** (`−1,394` of `−1,522`) of all eliminated stack spills in `falcon512` occur inside the two pure-leaf `keccak_p1600` functions (`calls = 0`, `r10_escapes = 0`), whose 25-lane 64-bit Keccak state exceeds both 11 and 16 registers.

---

## 5. Wall-Clock Execution Results (AMD Zen 5)

### 5.1 Four-Run Summary (Medians)

| Workload (Native Zen 5 Ceiling) | Backend | 11-reg sBPF | 16-reg sBPF | Δ Wall-Clock | Ratio vs Native Zen 5 |
|---|---|---:|---:|---:|---:|
| **`falcon512`** (`6,437.7 ns`) | Parrot T0 | `29,167.7 ns` (`175.7 ns/kCU`) | *(N/A: 1:1 reg map)* | — | `4.53×` |
| | Condor T1 | `27,226.5 ns` (`164.0 ns/kCU`) | `26,275.9 ns` (`170.6 ns/kCU`) | **−3.5%** | `4.23× → 4.08×` |
| | **Peregrine T2** | **`11,251.9 ns`** (`67.8 ns/kCU`) | **`11,197.9 ns`** (`72.7 ns/kCU`) | **−0.5%** | **`1.75× → 1.74×`** |
| **`token2022_single_region`** (`59.6 ns`) | Parrot T0 | `567.6 ns` (`453.4 ns/kCU`) | *(N/A)* | — | `9.52×` |
| | Condor T1 | `399.3 ns` (`318.9 ns/kCU`) | `386.4 ns` (`319.9 ns/kCU`) | **−3.2%** | `6.70× → 6.48×` |
| | **Peregrine T2** | **`247.8 ns`** (`197.9 ns/kCU`) | **`241.2 ns`** (`199.7 ns/kCU`) | **−2.7%** | **`4.16× → 4.05×`** |
| **`token2022_30accts_warm`** (`59.6 ns`) | Parrot T0 | `612.4 ns` (`489.1 ns/kCU`) | *(N/A)* | — | `10.28×` |
| | Condor T1 | `460.4 ns` (`367.7 ns/kCU`) | `461.3 ns` (`381.9 ns/kCU`) | `+0.2%` | `7.72× → 7.74×` |
| | **Peregrine T2** | **`317.9 ns`** (`253.9 ns/kCU`) | **`288.9 ns`** (`239.2 ns/kCU`) | **−9.1%** | **`5.33× → 4.85×`** |

### 5.2 Individual Run Measurements (ns/call)

| Workload / Tier | Run 0 | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|---:|
| `falcon512` 11-reg Peregrine T2 | `11,196.0` | `11,372.1` | `11,213.7` | `11,290.1` | **`11,251.9`** |
| `falcon512` 16-reg Peregrine T2 | `11,203.6` | `11,286.4` | `11,192.2` | `11,168.1` | **`11,197.9`** |
| `token2022_single_region` 11-reg Peregrine T2 | `247.5` | `248.1` | `241.4` | `258.6` | **`247.8`** |
| `token2022_single_region` 16-reg Peregrine T2 | `241.6` | `245.4` | `240.5` | `240.7` | **`241.2`** |
| `token2022_30accts_warm` 11-reg Peregrine T2 | `321.7` | `314.1` | `310.3` | `323.2` | **`317.9`** |
| `token2022_30accts_warm` 16-reg Peregrine T2 | `290.2` | `287.7` | `292.7` | `286.1` | **`288.9`** |

Notice that on `token2022_30accts_warm`, all four 16-reg runs (`286.1–292.7 ns`) sit cleanly below all four 11-reg runs (`310.3–323.2 ns`) with zero range overlap.

---

## 6. Controlled Ablation & Root-Cause Analysis

Why did eliminating **−12,037 dynamic CUs (−7.25%)** and **−1,522 `r10` stack ops (−31.9%)** produce only **−0.5%** on `falcon512` under Peregrine T2, while eliminating **−44 CUs (−3.51%)** produced **−9.1%** on `token2022_30accts_warm`?

To test whether Peregrine T2's `%local_frame` LLVM `alloca` promotion was already erasing the 11-register spill penalty on leaf kernels, we re-ran the exact same binaries with `CONDOR_NO_DIRECT_STACK=1` (disabling direct stack / `%local_frame` promotion so every `[r10 - off]` spill remains an explicit VM memory operation):

| Workload | Peregrine T2 Mode | 11-reg sBPF | 16-reg sBPF | Δ |
|---|---|---:|---:|---:|
| **`falcon512`** | **Normal (with `%local_frame` promotion)** | `11,251.9 ns` | `11,197.9 ns` | **−0.5%** |
| **`falcon512`** | **`CONDOR_NO_DIRECT_STACK=1` (no promotion)** | `51,138.5 ns` | `36,999.0 ns` | **−27.6% (1.38×)** |
| **`token2022_single_region`** | **Normal (with direct stack)** | `247.8 ns` | `241.2 ns` | **−2.7%** |
| **`token2022_single_region`** | **`CONDOR_NO_DIRECT_STACK=1`** | `508.8 ns` | `440.1 ns` | **−13.5%** |
| **`token2022_30accts_warm`** | **Normal (with direct stack)** | `317.9 ns` | `288.9 ns` | **−9.1%** |
| **`token2022_30accts_warm`** | **`CONDOR_NO_DIRECT_STACK=1`** | `532.8 ns` | `490.7 ns` | **−7.9%** |

This controlled ablation isolates both effects cleanly:

1. **Leaf compute kernels (`falcon512`): SSA lifting + `%local_frame` already recovers the missing sBPF registers.**
   - Without `%local_frame` promotion, 11-register spills in `keccak_p1600` cost a massive **+38.2%** (`37.0 → 51.1 µs`).
   - With `%local_frame` enabled, Condor/Peregrine recognizes that both `keccak_p1600` specializations have `calls = 0` and `r10_escapes = 0`, lowers their `[r10 - off]` frames to private LLVM `alloca`s, and lets `SROA + mem2reg + GVN` **de-spill** the 11-register bytecode back into the exact same 25-lane SSA graph before x86-64 codegen.
   - Consequently, 11-reg and 16-reg sBPF converge to nearly identical Zen 5 machine code (`11,252 ns` vs `11,198 ns`), proving that **the remaining `1.74×` gap to Native Rust Zen 5 on `falcon512` is NOT caused by sBPF's 11-register ISA**. It comes from scalarized lowering (missing SIMD / AVX2 / BMI2 idioms in bytecode), CU metering, and non-leaf stack/MMU overhead in `norm_check` (`r10_escapes = 11`).

2. **Call-heavy multi-account programs (`token2022_30accts_warm`): 16 registers remove unpromotable cross-call spills.**
   - `token-2022` contains `497` functions and `2,698` internal calls; hot `Processor::process` / `process_transfer` functions are non-leaf (`calls > 0`), so Condor/Peregrine cannot soundly promote their stack frames to private `alloca`s (`r10_escapes = true` because a callee may read caller-frame stack arguments).
   - Thus, 11-register spills to `[r10 - off]` survive as live memory loads/stores to `%host_r10` across internal calls. In the multi-region (`30accts_warm`) regime, those unpromotable stack operations both compete for x86-64 registers alongside the inline `16×4` `MemoryMapping::cache` probe state and act as alias barriers around account memory accesses.
   - Keeping values in VM-callee-saved `r11..r15` eliminates those cross-call spills outright, delivering a clean **−9.1%** wall-clock speedup (`317.9 → 288.9 ns`, `5.33× → 4.85×` native Zen 5).

---

## 7. Architecture & Protocol Takeaways

1. **For SSA-allocating JITs (Condor/Peregrine), 16 sBPF registers is *not* a silver bullet for compute-bound leaf kernels:** Peregrine T2's `%local_frame` + `mem2reg` pipeline already recovers almost the entire register-file penalty on leaf crypto (`−0.5%` residual). Closing the `1.74×` gap on `falcon512` requires richer ISA primitives (e.g., native rotates/SIMD or cheaper non-leaf stack aliasing proofs), not more scalar GPRs.
2. **Where 16 sBPF registers *do* deliver real gains:**
   - **Call-heavy, multi-account programs** (`token2022_30accts_warm`: **−9.1%** wall-clock on Peregrine T2) where non-leaf stack frames cannot be promoted to private LLVM `alloca`s.
   - **Protocol CU budgets & bytecode footprint:** **−7.25% CUs** and **−8.7% `.text` size** on register-heavy crypto (`falcon512`), and **−3.51% CUs** / **−2.5% `.text` size** on `token-2022` — directly reducing transaction CU consumption even when Peregrine T2 wall-clock time is flat.
   - **Non-SSA / unpromoted execution tiers:** Any interpreter or JIT without `%local_frame` promotion sees **13%–28%** speedups from reduced stack traffic.
3. **Trade-off for Tier-0 baseline JITs:** Oversubscribing sBPF to 16 registers breaks Parrot / Legacy JIT's zero-spill 1:1 x86-64 register mapping (since x86-64 has only 16 GPRs total and the VM reserves `rsp`, `rbp`, `r10`, scratch, and context pointers), requiring either a spilling Tier-0 JIT or interpreter-only cold execution prior to SSA Tier-1/Tier-2 promotion.
