# Condor (Tier 1) Implementation Guide

This document explains how **Condor** (Tier 1 of the **Aviary** three-tier execution stack in `solana-sbpf`) works. It describes each component we built, why we designed it that way, how it integrates with `solana-sbpf 0.32.0` and live **Agave 5.0** mainnet replay, and the measured results on both offline 100-slot replay and live mainnet validator traffic.

---

## 1. What Condor Is

Condor is the **Tier 1** whole-program static LLVM `-O2` JIT inside `solana-sbpf` (`src/aviary/condor.rs`), sitting between **Parrot** (Tier 0 baseline JIT) and **Peregrine** (Tier 2 PGO specializing JIT; see `PEREGRINE.md`):

- **Tier 0 (Parrot JIT)** runs cold programs immediately with instant compile time.
- **Tier 1 (Condor LLVM JIT)** compiles hot verified sBPF bytecode (`v0` to `v4`) asynchronously in the background into native x86-64 machine code with LLVM 18 (`opt -O2` and `llc -O2 -mcpu=native`).
- **Tier 2 (Peregrine LLVM JIT)** further specializes the hottest instruction discriminators of Tier 1 programs with PGO `-O3` (see `PEREGRINE.md`).

Condor promotes a program automatically during execution when it crosses a compute-unit (CU) threshold (configurable via `AVIARY_PROMOTE_CU`; default `5,000,000` CU in live Agave, `10,000,000` CU in offline `seashell-replay` evaluation).

Condor is **consensus-exact on its own**. It does not pause mid-program to hand off a trap to Parrot. Every normal exit, syscall, CPI realloc, CU exhaustion, and runtime fault returns the exact same result, CU count, log output, and account state as Parrot JIT and the sBPF interpreter.

Condor does **not** yet include:
- Out-of-process `seccomp-bpf` sandboxing and a custom W^X relocatable `.o` code arena (currently compiles via `opt`/`llc`/`clang -shared` subprocesses on dedicated background worker threads and loads via `dlopen`).

---

## 2. How Aviary / Condor Integrates Into `solana-sbpf 0.32.0`

All Aviary code lives under `src/aviary/`:
- `src/aviary/mod.rs` — Unified lazy `OnceLock` env-var configuration (`AVIARY=1`), bounded asynchronous background compiler worker pool (`aviary-cc-*`), `Arc`-safe promotion budgeting (`max_t1_programs`), live A/B tier router (`call` / `window` / `off`), and thread-local `AviaryExecInfo` metadata for Agave.
- `src/aviary/condor.rs` — Tier 1 `ProgramSnapshot`, sBPF lifter, CFG compaction, interprocedural ABI liveness, sharded LLVM IR emitter, and `CondorSlot` / `CondorCompiled` runtime.
- `src/aviary/peregrine.rs` — Tier 2 feedback vector, 8-sample PGO tracer, `DirectMapped` + single-region guards, and hot-only `-O3` compiler.

Changes outside `src/aviary/` remain minimal across five files:

### `src/lib.rs`
- Exposes `pub mod aviary;` on `cfg(all(not(target_os = "windows"), target_arch = "x86_64"))`.

### `src/elf.rs` — `Arc`-Backed Per-Executable Promotion Slot
- **What we did**: Added `pub condor: Arc<crate::aviary::condor::CondorSlot>` to `Executable<C>`. `CondorSlot` holds atomic heat counters (`cum_cu`, `calls`), an atomic state machine (`SLOT_COLD` → `SLOT_COMPILING` → `SLOT_READY` / `SLOT_FAILED`), a lock-free `AtomicPtr<CondorCompiled>`, and the embedded `peregrine::PeregrineSlot`.
- **Why `Arc`**: In live Agave validators, `ProgramCache` can evict or replace an `Executable` while a background worker thread is mid-compilation. Holding an `Arc<CondorSlot>` clone in the compile job guarantees memory safety without blocking replay or holding references to `Executable<C>`. Every hot-path dispatch still executes only one `Acquire` pointer load (zero mutexes).

### `src/memory_region.rs` — Mapping Generation Counter
- **What we did**: Added a monotonic `generation: u64` counter to `MemoryMapping`. `get_regions_mut()` and `replace_region()` increment it; `generation()` exposes it inline.
- **Why**: Most syscalls (`sol_log_*`, `sol_memcpy_`, hash syscalls) do not modify VM memory regions. Condor caches the flat region table and software TLB across syscalls and only rebuilds them when `generation()` changes (e.g., CPI account realloc / direct-mapping CoW replacement).

### `src/vm.rs` — Three-Tier Dispatch, Async Promotion & Live A/B Hooks
- **What we did**: Inside `ExecutionMode::Jit` in `EbpfVm::execute_program()`, Aviary checks `executable.condor.get_compiled_ref()`. When ready, it queries `aviary::select_ab_tier()` (always `2` in production `ab_mode=off`, or rotating across `AVIARY_AB_TIERS` in live A/B benchmarking) and dispatches to Peregrine T2, PGO sampling, Condor T1, or Parrot T0. Cold programs run Parrot T0 and call `CondorSlot::record_parrot_and_maybe_promote()` to trigger non-blocking background compilation once thresholds are met. After execution, `aviary::set_last_exec_info(...)` publishes lightweight TLS metadata consumed by Agave's `program-runtime/src/aviary_ab.rs`.

### Agave Integration (`/home/ubuntu/dev/agave`)
- `Cargo.toml`: patches `solana-sbpf = { path = "/home/ubuntu/dev/sbpf" }` under `[patch.crates-io]`.
- `program-runtime/src/aviary_ab.rs` & `program-runtime/src/vm.rs`: zero-contention TLS-batched live A/B reporter (`AVIARY_AB_DIR`) measuring Agave's exact `this_call_ns` (self-execution time excluding nested CPIs) and atomically flushing `report_latest.txt` and `report_latest.json`.

---

## 3. End-to-End Compilation and Execution Flow

When a program crosses `AVIARY_PROMOTE_CU` / `AVIARY_PROMOTE_CALLS`:

1. **Zero-Stall Snapshot (`ProgramSnapshot::from_executable`)**: On the replay thread (`< 100 µs`), copy `.text`, `.rodata`, syscall hashes, `SBPFVersion`, `Config`, and `entry_pc` into a `Send + 'static` `ProgramSnapshot`, transition `CondorSlot` from `SLOT_COLD` → `SLOT_COMPILING`, and enqueue a `CompileJob::Tier1` onto the bounded `aviary-cc-*` worker pool (channel cap `128`). Replay continues uninterrupted in Parrot T0 while LLVM compiles off-thread. (Synchronous mode `AVIARY_ASYNC=0` remains available for deterministic tests and offline benches.)
2. **Decode (`decode_program`)**: Read verified sBPF instructions into `Vec<Option<DecodedInsn>>`, handling 2-slot `LDDW` instructions and SBPF `v0`–`v4` semantics.
3. **Discover functions (`lift_snapshot`)**: Find all reachable function entry PCs.
4. **Compact CFGs (`find_noreturn_functions`, `analyze_function`)**: Find transitive noreturn panic wrappers, build per-function basic blocks, and run stack escape + must-init analysis.
5. **Analyze ABI (`analyze_calling_conventions`)**: Run interprocedural backward liveness to compute exact live inputs and extra return registers per function.
6. **Emit LLVM IR (`emit_ir_preamble`, `emit_function`, `emit_entry_wrapper`)**: Emit compact textual LLVM 18 IR split into contiguous PC-order shards for large programs.
7. **Compile and publish (`compile_snapshot`)**: Run `opt -O2` and `llc -O2 -mcpu=native` in parallel across shards (capped at `(avail / (workers * 2)).clamp(2, 6)` shards per job in async mode so background compilation never starves Agave replay threads), link one `.so` with `clang -shared`, `dlopen` it, resolve `condor_entry`, and atomically publish `CondorCompiled` into `CondorSlot` (`SLOT_READY`).
8. **Execute (`CondorCompiled::invoke`)**: Fill `CondorCtx` on the Rust stack (region table, TLB, initial CU meter, stack host base, trampoline pointers), call `condor_entry(ctx, r1..r5)`, and write back `vm.due_insn_count` and `vm.program_result`.

---

## 4. Key Design Choices & Fixes

### 4.1 Reachable Function Discovery and Transitive `#[noreturn]` CFG Compaction
- `lift_snapshot()` collects only `entry_pc`, internal `CALL_IMM` targets, and (if the program uses `CALL_REG`) `.text`-aligned pointers found in `LDDW` immediates and `.rodata`.
- `find_noreturn_functions()` runs a fixed-point pass marking internal functions that cannot reach `EXIT` or a returning call (Rust panic wrappers have no trailing `EXIT`), stopping CFG fallthrough past every panic site.
- **Measured effect**: `TokenzQd` basic-block duplication dropped from `7.27x` to `1.01x` (`.text` `7.3 MB` → `1.08 MB`, compile `13.8 s` → `2.3 s`), and `JUP6` / `Etrn` / `LBUZ` compile times dropped by `85%–93%`, eliminating all 60-second timeouts.

### 4.2 Three-Tier Stack Handling (`solana-sbpf 0.32.0` Flat Contiguous Stack)
In `solana-sbpf 0.32.0`, stack frame gaps were removed across all SBPF versions (stack is flat contiguous memory; `is_direct_stack` checks `off >= -(stack_frame_size as i32) && off + width <= 0`):

1. **Private LLVM `alloca` (`%local_frame`) — non-escaping leaf functions**:
   Qualifies only when `!version.manual_stack_frame_bump()`, every `r10` use is a constant-offset load/store inside `[-stack_frame_size, 0]`, the function makes **no** internal/indirect calls (preserving sBPF's `>5`-arg stack-passed ABI), and a forward must-init bitset proves every loaded byte was written earlier on all paths from entry. LLVM SROA/`mem2reg` promotes these spills directly into x86-64 GPRs.
2. **Direct host stack (`[host_r10 + off]`) — non-leaf or escaping fixed-frame functions**:
   Computes `host_r10 = ctx.stack_host_base + (depth + 1) * stack_frame_size` once at entry and lowers constant-offset `[r10 + off]` accesses directly with zero MMU bounds checks (keeping pre-store CU checks on writes).
3. **General software MMU — dynamic frames (`V1`/`V2`) or indirect stack pointers**:
   Any non-constant stack address or pointer copied out of `r10` routes through `@condor_load_*` / `@condor_store_*`.

### 4.3 Three-Level Software MMU & Agave 5.0 Direct Mapping
`CondorCtx` maintains:
1. **Flat 8-entry region table (`ctx.regions[vaddr >> 32]`)**: Covers single-region buckets (`.rodata`, flat contiguous stack, heap, or single-region input) in 3–4 x86-64 instructions using a single `llvm.usub.sat.i64(len, width - 1)` bounds check.
2. **8-entry direct-mapped software TLB (`ctx.tlb[(vaddr >> 13) & 7]`)**: Handles Agave 5.0's direct-mapped multi-region bucket 4 (where account headers and account data buffers occupy separate `MemoryRegion`s).
3. **Rust slow-path trampoline**: Invokes `MemoryMapping::load_second_attempt` / `store_second_attempt`, preserving Agave's direct-mapping CoW `AccessViolationHandler` (copy-on-write account cloning on first write) and exact `AccessViolation` errors.

*(Note: on `solana-sbpf 0.28.0` / branch `condor/replay`, Condor also includes the bit-exact V0 gapped-stack fast path in `regions[2]` which eliminated 33.3M slow MMU calls/pass; in `0.32.0`, stack gaps are gone so bucket 2 uses the flat region fast path directly.)*

### 4.4 Cold Miss Split and Helper Calling Convention (`MmuMode::FastccNoinline`)
- TLB lookup and Rust slow-path calls live in separate `noinline cold` tail-called helpers (`@condor_load_miss_*`, `@condor_store_miss_*`), keeping fast MMU helpers compact and straight-line with `!prof` branch weights (`100000 : 1`) and `ptr noalias nocapture %ctx`.
- `FastccNoinline` remains the default after A/B testing (`auto`/`hint`/`always` bloated `.text` 2x–3x on 150k–545k-insn DeFi binaries; `preserve_mostcc` hit LLVM 18.1.3 x86-64 codegen bugs).

### 4.5 Exact Live-Only Internal Calling Convention
- `analyze_calling_conventions()` computes per-function `live_args`, `multi_ret`, and `extra_in` via fixed-point backward liveness, scoping indirect-call metadata strictly to `call_reg_targets`.
- Emits `fastcc %FnRet @sbpf_fn_<pc>(ptr noalias nocapture %ctx, i64 %cu_in, i64 %depth, <only live args>)` and drops `%arg10` on fixed-frame programs, keeping 80%+ of internal calls completely within x86-64's 6 `fastcc` argument GPRs with zero stack spills.

### 4.6 Consensus-Exact CU Metering, Zero-UB Lowering, and Fault Precedence
- Accumulates straight-line instruction counts (`pending_insns`) per basic block in SSA `cu_rem: i64` and checks `cu_rem < 0` before every externally visible side effect (non-private stores, syscalls, internal/indirect calls, loop back-edges, `EXIT`).
- On any runtime fault, deducts pending instructions through the faulting PC and checks `cu_rem < 0` first so `ExceededMaxInstructions` takes exact precedence.
- Emits zero-UB guest integer ops (no `nsw`/`nuw`, masked shifts, explicit `0` and `INT_MIN / -1` division guards, exact 32-bit sign/zero extension per `SBPFVersion`).

### 4.7 Pre-Resolved Syscalls, `generation()` Resync & Contiguous PC-Order Sharding
- Resolves `CALL_IMM` syscall hashes once at lift time into dense indices into `CondorCompiled::syscalls`.
- Only re-syncs `regions` / `tlb` after a syscall when `vm.memory().generation()` changes.
- Partitions large binaries (`> 20,000` insns) in **contiguous PC order** weighted by basic-block count (preserving intra-shard Rust inlining and `.text` locality) and uses `-inline-threshold=100` above 50k insns.

---

## 5. Verification & Benchmark Results

### 5.1 Live Agave 5.0 Mainnet Validator A/B (Real Mainnet Traffic at Tip)
Measured on **live Solana mainnet replay** via `/mnt/nvme1/tgt/agave-kvjit/release/agave-validator --experimental-parrot-jit` (`solana-sbpf 0.32.0`, branch `aviary/0.32`, AMD EPYC 9275F, LLVM 18.1.3, `AVIARY_AB_MODE=call`, `AVIARY_AB_TIERS=0,1,2`, `AVIARY_MAX_T1_PROGRAMS=64`, `AVIARY_COMPILE_THREADS=6`) over **13.7 minutes at mainnet tip** (**10,930,176 invocations**, **211.9B CU** across **1,392 programs**, measuring Agave's self-execution `this_call_ns` excluding nested CPIs):

- **Consensus fidelity**: **0 dead slots**, **0 bank hash mismatches**, **0 panics**, staying locked at mainnet tip throughout all background compilations (`62` T1 programs compiled at `9.45 s` avg; `132` T2 specs compiled at `4.84 s` avg; `0` dropped telemetry batches).
- **Whole-chain (all 1,392 programs, 70.7B CU/arm)**:
  - Parrot T0: `2,758.7 ns/1kCU` (`195.20 s`) → **Condor T1: `1,592.1 ns/1kCU` (`112.39 s`) = `1.73x` vs Parrot** (rising to **`1.83x`** with Peregrine T2).
- **Promoted T1+ (top 62 programs = 86.8% of mainnet CU, 61.4B CU/arm)**:
  - Parrot T0: `2,707.7 ns/1kCU` (`166.36 s`) → **Condor T1: `1,364.8 ns/1kCU` (`83.59 s`) = `1.98x` vs Parrot** (rising to **`2.14x`** with Peregrine T2).
- **Representative live mainnet programs (Condor T1 vs Parrot T0)**:
  - `zod11Jzp72T6` (98.8B CU): `2,110.4` → `997.5 ns/1kCU` (**`2.12x`**)
  - `pAMMBay6oceH` (Pump AMM, 21.8B CU): `3,480.9` → `1,634.4 ns/1kCU` (**`2.13x`**)
  - `ATokenGPvbdG` (Assoc. Token, 8.5B CU): `4,102.6` → `2,086.1 ns/1kCU` (**`1.97x`**)
  - `6EF8rrecthR5` (Pump.fun, 7.0B CU): `3,922.4` → `1,873.1 ns/1kCU` (**`2.09x`**)
  - `TokenzQdBNbL` (Token-2022): **`2.37x`**, `LBUZKhRxPF3X` (Meteora DLMM): **`2.39x`**, `CAMMCzo5YL8w` (Raydium CLMM): **`2.28x`**, `MemoSq4gqABA`: **`3.01x`**.

### 5.2 Offline 100-Slot Differential Replay (`seashell-replay`, `solana-sbpf 0.28.0`)
Single-core pinned (`CONDOR_PIN_CORE=12`) 3-round p50 replay of 100 consecutive mainnet slots (`470154817..=470154916`, **38,628 transactions**, **539 programs / 527 invoked**, **47,198 accounts**, `promote_cu = 10,000,000`):

- **Fidelity vs. Parrot JIT**: `0` outcome/error diffs, `0` CU diffs, `0` syscall diffs, `0` log diffs, exact 47,198-account state hash (`0xfe656fd392b00e77`), `28 / 28` hot programs promoted (`0` failures/timeouts, avg `3.25 s`, `68.5%` of CUs).
- **Promoted 28 programs (instructions only)**: `2,323.8 ms` (Parrot) / `1,950.9 ms` (Legacy) → **`824.9 ms`** (Condor T1) = **`2.82x` vs Parrot** (**`2.36x` vs Legacy**); 28/28 programs faster (`2.38x–4.27x`).
- **Whole-chain instructions (all 527 programs)**: `2,975.2 ms` (Parrot) / `2,481.0 ms` (Legacy) → **`1,454.9 ms`** = **`2.04x` vs Parrot** (**`1.71x` vs Legacy**).
- **Total execution (instructions + syscalls)**: `4,664.9 ms` (Parrot) → **`3,074.4 ms`** = **`1.52x` vs Parrot** (`1.35x` vs Legacy).

| Program | Ver | Insns | Compile | Runs | Legacy JIT | Parrot JIT | Condor T1 | vs Parrot | vs Legacy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pAMMBay6...MfXEA` | V0 | 144,954 | 2.5 s | 10,485 | 469.21 ms | 549.20 ms | **180.56 ms** | **3.04x** | **2.60x** |
| `6EF8rrec...EwF6P` | V0 | 223,691 | 3.1 s | 4,526 | 208.15 ms | 254.02 ms | **94.25 ms** | **2.70x** | **2.21x** |
| `ATokenGP...A8knL` | V0 | 11,507 | 1.4 s | 18,008 | 206.56 ms | 252.64 ms | **79.46 ms** | **3.18x** | **2.60x** |
| `TokenzQd...PxuEb` | V0 | 66,455 | 2.3 s | 41,921 | 166.86 ms | 209.46 ms | **65.70 ms** | **3.19x** | **2.54x** |
| `LBUZKhRx...aPwxo` | V0 | 251,660 | 2.8 s | 4,681 | 141.23 ms | 174.06 ms | **66.03 ms** | **2.64x** | **2.14x** |
| `EtrnLzgb...1cjWih` | V3 | 397,468 | 3.1 s | 3,671 | 96.73 ms | 97.85 ms | **40.19 ms** | **2.43x** | **2.41x** |
| `JUP6LkbZ...VTaV4` | V0 | 249,941 | 3.3 s | 4,081 | 62.58 ms | 78.36 ms | **29.29 ms** | **2.67x** | **2.14x** |
| `goonuddt...URSLE` | V0 | 33,175 | 1.9 s | 323 | 29.63 ms | 30.72 ms | **7.20 ms** | **4.27x** | **4.12x** |
| `SiVKATvf...wdZCc` | V0 | 545,453 | 4.9 s | 161 | 12.33 ms | 15.33 ms | **5.78 ms** | **2.65x** | **2.13x** |

---

## 6. Runtime Configuration (Aviary Unified Environment Variables)

| Variable | Default | Purpose |
|---|---|---|
| `AVIARY=1` | off | Enable full Aviary stack (Condor T1 + Peregrine T2 + async background pool) |
| `AVIARY_MODE` | `peregrine` (if `AVIARY=1`) | Explicitly select `off`, `condor` (T1 only), or `peregrine` (T1+T2) |
| `AVIARY_ASYNC` | `1` | `1` for off-thread background compilation; `0` for synchronous compile in tests/benches |
| `AVIARY_COMPILE_THREADS` | `4` | Number of `aviary-cc-*` background compiler worker threads |
| `AVIARY_MAX_T1_PROGRAMS` | `64` | Maximum concurrent programs promoted to Condor Tier 1 |
| `AVIARY_PROMOTE_CU` | `5000000` | Minimum Tier 0 CUs before promoting a program to Condor Tier 1 |
| `AVIARY_PROMOTE_CALLS` | `64` | Minimum Tier 0 calls before promoting a program to Condor Tier 1 |
| `AVIARY_AB_DIR` | unset | Directory for Agave's live A/B reporter (`report_latest.txt` / `.json`); also enables Aviary |
| `AVIARY_AB_MODE` | `call` (if `AB_DIR` set) / `off` | Live A/B routing mode: `call` (per-invocation round-robin), `window` (wall-clock rotation), or `off` |
| `AVIARY_AB_TIERS` | `0,1,2` | Comma-separated tiers to rotate in A/B mode (`0`=Parrot, `1`=Condor, `2`=Peregrine) |
| `AVIARY_AB_WINDOW_SECS` | `10` | Window duration in seconds when `AVIARY_AB_MODE=window` |

---

## 7. What Remains for Production Hardening

- **Out-of-process `seccomp-bpf` compiler worker + W^X code arena**: Return plain relocatable `.o` bytes from a sandboxed worker process, validate relocations against an explicit allowlist, and install into a strict `PROT_READ | PROT_EXEC` arena (replacing `dlopen`).
- **Disk artifact cache**: Optionally persist verified compiled T1/T2 artifacts keyed by `(program_elf_hash, sbpf_version, cpu_features)` across validator restarts so hot mainnet programs start warm immediately.
