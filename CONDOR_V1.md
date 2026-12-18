# Condor v1 Implementation Guide

This document explains how Condor v1 works. It describes each part we built, why we built it that way, and the measured effect on Solana mainnet replay.

---

## 1. What Condor v1 Is

Condor v1 is a two-tier execution engine inside `solana-sbpf` (`src/condor/mod.rs`).

- **Tier 0 (Parrot JIT)** runs cold programs immediately with fast compile time.
- **Tier 1 (Condor LLVM JIT)** compiles hot verified sBPF bytecode (`v0` to `v4`) into native x86-64 machine code with LLVM 18 (`opt -O2` and `llc -O2`).

Condor v1 promotes a program automatically during execution when that program exceeds a compute-unit (CU) threshold (default in replay evaluation: `10,000,000` CUs).

Condor v1 is **consensus-exact on its own**. It does not pause mid-program to hand off a trap to Parrot. Every normal exit, syscall, CU exhaustion, and runtime fault returns the exact same result, CU count, log output, and account state as Parrot JIT and the sBPF interpreter.

Condor v1 does **not** yet include:
- Tier 2 speculative specialization per instruction discriminator or account shape.
- An out-of-process `seccomp-bpf` compiler worker with a custom W^X code arena (v1 runs `opt`, `llc`, and `clang -shared` as subprocesses and loads the result with `dlopen`).

---

## 2. How Condor v1 Integrates Into `solana-sbpf`

We kept changes outside `src/condor/mod.rs` small and isolated to four files.

### `src/elf.rs` — Per-Executable Promotion Slot
- **What we did**: Added `pub condor: CondorSlot` to `Executable<C>`. `CondorSlot` holds atomic heat counters (`cum_cu`, `calls`), a state byte (`COLD`, `READY`, `FAILED`), and a lock-free `AtomicPtr<CondorCompiled>`.
- **Why we did it**: Every hot-path dispatch only executes one `Acquire` pointer load. It takes no mutex lock during steady-state execution.

### `src/memory_region.rs` — Mapping Generation Counter
- **What we did**: Added a monotonic `generation: u64` counter to `MemoryMapping`. `get_regions_mut()` and `replace_region()` increment this counter. `generation()` exposes it inline.
- **Why we did it**: Most syscalls (such as `sol_log_*`, `sol_memcpy_`, or hash syscalls) do not change VM memory regions. Condor caches the region table and software TLB across syscalls and only rebuilds them when `generation()` changes.

### `src/vm.rs` — Dispatch and Online Promotion
- **What we did**: Updated `ExecutionMode::ParrotJit` in `EbpfVm::execute_program()`. If Condor is enabled and `executable.condor.get_compiled_ref()` returns `Some`, the VM calls `condor_prog.invoke(executable, self)`. Otherwise, the VM runs Parrot JIT and then calls `executable.condor.record_parrot_and_maybe_promote(executable, instruction_count)`.
- **Why we did it**: Cold programs pay zero LLVM compile time. Hot programs switch to Tier 1 on the next invocation after crossing the CU threshold.

### `crates/seashell-replay/src/condor_bench.rs` — Mainnet Evaluation Harness
- **What we did**: Added the `seashell-replay condor` command to replay 100 consecutive mainnet slots (`470154817..=470154916`, 38,628 transactions, 539 programs, 47,198 accounts). It compares Legacy JIT, Parrot JIT, and Condor on both speed and exact output.
- **Why we did it**: Synthetic microbenchmarks hide large-ELF compile blowups, gapped stack bugs, and rare ABI edge cases. Full mainnet differential testing caught every bug before we trusted any speedup number.

---

## 3. End-to-End Compilation and Execution Flow

When a program crosses the CU threshold:

1. **Decode (`decode_program`)**: Read verified sBPF instructions into `Vec<Option<DecodedInsn>>`, handling 2-slot `LDDW` instructions and SBPF `v0`–`v4` differences.
2. **Discover functions (`lift_executable`)**: Find all reachable function entry PCs.
3. **Compact CFGs (`find_noreturn_functions`, `analyze_function`)**: Find transitive noreturn panic wrappers, build per-function basic blocks, and run stack escape + must-init analysis.
4. **Analyze ABI (`analyze_calling_conventions`)**: Run interprocedural backward liveness to compute exact live inputs and extra return registers per function.
5. **Emit LLVM IR (`emit_ir_preamble`, `emit_function`, `emit_entry_wrapper`)**: Emit compact textual LLVM 18 IR split into contiguous PC-order shards for large programs.
6. **Compile and load (`compile_executable`)**: Run `opt -O2` and `llc -O2 -mcpu=native` in parallel across shards, link one `.so` with `clang -shared`, open it with `dlopen`, resolve `condor_entry`, and publish the pointer into `CondorSlot`.
7. **Execute (`CondorCompiled::invoke`)**: Fill `CondorCtx` on the Rust stack (region table, TLB, initial CU meter, stack host base, trampoline function pointers), call `condor_entry(ctx, r1..r5)`, and write back `vm.due_insn_count` and `vm.program_result`.

---

## 4. What We Built and Why (Design Choices and Fixes)

This section explains the specific engineering changes that took Condor v1 from an early `1.44x` prototype (with 3 compile timeouts and a 1-CU soundness bug) to a clean `2.04x` whole-chain / `2.82x` promoted engine with `0` diffs.

### 4.1 Reachable Function Discovery and Transitive `#[noreturn]` CFG Compaction

**What we did**:
- Stopped lifting every symbol in `executable.get_function_registry()`. Instead, `lift_executable()` collects only `entry_pc`, internal `CALL_IMM` targets, and (if the program uses `CALL_REG`) `.text`-aligned pointers found in `LDDW` immediates and `.rodata`.
- Stopped basic-block fallthrough after `abort` and `sol_panic_` syscalls.
- Added `find_noreturn_functions()`: a fixed-point pass that marks an internal function as noreturn when none of its paths can reach `EXIT` or a returning call. `analyze_function()` then stops CFG fallthrough after any `CALL_IMM` to a noreturn function.

**Why we did it**:
- Rust compiles panic sites into calls to helper wrappers (`core::panicking::panic`, `panic_bounds_check`, `panic_fmt`, and so on) with **no `EXIT` instruction after the call**.
- Without transitive noreturn detection, Condor traced fallthrough past every panic call into unrelated instructions below it. In `TokenzQd` (`Token-2022`), basic blocks duplicated **`7.27x`** (`105,000` emitted blocks for `14,500` unique blocks, `.text` = `7.3 MB`).
- Large DeFi programs (`JUP6`, `Etrn`, `LBUZ`, `6Vo3`, `DF1ow`, `proVF`) exploded in IR size and hit the 60-second compile timeout.

**Measured effect**:
- `TokenzQd` duplication dropped from `7.27x` to `1.01x` (`14.6k` blocks, `.text` `7.3 MB` → `1.08 MB`, compile `13.8 s` → `2.3 s`).
- `JUP6` compile dropped `46.7 s` → `3.3 s` (-93%); `Etrn` dropped `27.1 s` → `3.1 s` (-89%); `LBUZ` dropped `19.0 s` → `2.8 s` (-85%).
- All 3 previous 60-second timeouts disappeared (`28 / 28` hot programs promote at `3.25 s` average).

---

### 4.2 Three-Tier Stack Handling and the `Etrn` Soundness Fix

**What we did**:
Condor handles sBPF stack frame pointer `r10` in three tiers:

1. **Private LLVM `alloca` (`%local_frame`) — non-escaping leaf functions (V0/V3)**:
   A function qualifies only when **all** of these hold:
   - Fixed stack frames (`!version.manual_stack_frame_bump()`).
   - Every use of `r10` is a constant-offset load or store `[r10 + off]` inside `[-4096, 0]`.
   - The function makes **no** internal calls (`CALL_IMM` internal or `CALL_REG`).
   - A forward must-init dataflow pass (`[u64; 64]` bitset over 4096 frame bytes) proves every byte loaded from `[r10 + off]` was written earlier in this same function on **all** paths from `entry_pc`.
   When all four hold, Condor lowers the frame to a private LLVM `alloca` sized to `align8(-min_stack_off)`. LLVM SROA/`mem2reg` promotes stack spills directly into x86-64 registers with zero MMU checks and zero pre-store CU checks.

2. **Direct host stack (`[host_r10 + off]`) — non-leaf or escaping fixed-frame functions (V0/V3)**:
   When `r10` escapes (or the function calls another internal function, or fails must-init), Condor computes `host_r10 = ctx.stack_host_base + (depth + 1) * stack_frame_size` once at function entry. Constant-offset `[r10 + off]` loads and stores inside `[-4096, 0]` compile directly to `[host_r10 + off]` with zero MMU bounds checks (keeping the pre-store CU check on writes).

3. **General software MMU — dynamic frames (V1/V2) or indirect stack pointers**:
   Any non-constant stack address or pointer copied out of `r10` goes through `@condor_load_*` / `@condor_store_*`.

**Why we did it**:
- Stack accesses are the highest-frequency memory operations in sBPF programs. Avoiding MMU calls on `[r10 + const_off]` removes millions of bounds checks and lets LLVM keep local variables in CPU registers.
- **Why leaf-only + must-init**: During our first uncapped 28-program mainnet run, `Etrn` (V3, 397k insns) showed a single 1-CU diff in transaction #6229 (`221373` vs `221372`). Testing with `CONDOR_NO_DIRECT_STACK=1` isolated the cause: in sBPF's `>5`-argument ABI, a caller writes extra arguments into its own stack frame and the callee reads them from the VM stack. Promoting a non-leaf caller to a private LLVM `alloca` hid those writes from the callee. Marking any function with an internal or indirect call as `r10_escapes = true` (plus the must-init check on readers) made the promotion 100% sound and restored `0 / 38,628` diffs while keeping non-leaf functions on the fast `[host_r10 + off]` path.

---

### 4.3 Software MMU and the Bit-Exact V0 Gapped-Stack Fast Path (`regions[2]`)

**What we did**:
- Built a 3-level software MMU in `CondorCtx`:
  1. **Flat 8-entry region table (`ctx.regions[vaddr >> 32]`)**: Covers single-region VM address buckets directly in 3–4 x86-64 instructions using a single-compare `llvm.usub.sat.i64(len, width - 1)` bounds check (`icmp ult` for width 1).
  2. **Dedicated V0 gapped-stack fast path (`ctx.regions[2]`)**: For SBPF V0 (4096-byte stack frames separated by 4096-byte unmapped gaps), `sync_regions_and_tlb()` stores the stack region in `regions[2]` when `gap == 4096 && (len & 4095) == 0`. In `@condor_load_*` / `@condor_store_*`, when `(vaddr >> 32) == 2`:
     - Check `(soff & 8191) <= 4096 - width && soff < (len << 1)` (rejects accesses that touch or cross a gap, or go past stack end).
     - Translate host offset with `((soff >> 1) & -4096) | (soff & 8191)`.
  3. **8-entry direct-mapped software TLB (`ctx.tlb[(vaddr >> 13) & 7]`) + Rust slow-path trampoline**: Handles multi-region buckets, unaligned spans, and direct-mapping CoW `AccessViolationHandler` callbacks.

**Why we did it**:
- Profiling the initial `1.44x` prototype with `CONDOR_PROFILE=1` revealed **33.3 million** Rust slow-path MMU calls per pass (`853 ms` spent inside Rust trampolines).
- The root cause was that `sync_regions_and_tlb()` skipped any region with `gap != 0`. In SBPF V0, **every** indirect stack access through a pointer in `r1..r9` (such as Rust slices, `&mut` references to stack structs, or `memcpy` targets on the stack) hit `regions[2]`, saw `len == 0`, missed the TLB, and trapped out to Rust.

**Measured effect**:
- `slow_loads` dropped from `~19M` to **`0`**.
- `slow_stores` dropped from `~14M` to **`0`**.
- Promoted program speedup jumped immediately from `1.70x` to `~2.4x` before any later ABI or sharding gains.

---

### 4.4 Cold Miss Split and Helper Calling Convention (`MmuMode::FastccNoinline`)

**What we did**:
- Split the TLB lookup and Rust slow-path call out of `@condor_load_*` / `@condor_store_*` into separate `noinline cold` helpers (`@condor_load_miss_*`, `@condor_store_miss_*`) reached via a tail call.
- Marked all fast-path branches with `!prof` branch weights (`100000 : 1`) and tagged `%ctx` with `ptr noalias nocapture`.
- Kept `MmuMode::FastccNoinline` as the default for `@condor_load_*` / `@condor_store_*`.

**Why we did it**:
- Keeping the cold TLB + Rust call inside the fast helper polluted instruction caches and forced extra callee-saved register spills on the hot path. Splitting it out made each fast helper tiny and straight-line.
- We A/B tested four MMU inlining modes (`fastcc` noinline, `auto`, `hint`, `always`) and also tested `preserve_mostcc`:
  - `preserve_mostcc` triggered confirmed LLVM 18.1.3 x86-64 codegen bugs and was removed.
  - `auto` / `hint` / `always` helped tiny hot loops slightly, but bloated `.text` by `2x–3x` on big programs (`150k–545k` insns), causing L1i/L2 cache misses and slower aggregate execution.
  - `FastccNoinline` gave the best whole-chain and aggregate promoted performance while keeping `.text` compact.

---

### 4.5 Exact Live-Only Internal Calling Convention and Dropping `%arg10`

**What we did**:
- Extended `analyze_calling_conventions()` to run a fixed-point backward liveness pass across all functions and compute three bitmasks per function:
  - `live_args`: the exact subset of `r1..r5` read on entry (plus `r10` only when `version.manual_stack_frame_bump()`).
  - `multi_ret`: which of `r1..r5` a caller actually reads after a call returns (for rare multi-register returns; stored in `ctx.ret_regs` only when needed).
  - `extra_in`: rare non-ABI live inputs (`r0`, `r6..r9`; passed via `ctx.extra_in` only when needed).
- Scoped `call_reg_multi_ret` and `any_extra_in` strictly to `call_reg_targets` instead of all functions in the program.
- Emitted internal functions with signature:
  `fastcc %FnRet @sbpf_fn_<pc>(ptr noalias nocapture %ctx, i64 %cu_in, i64 %depth, <only live args>)`
- Dropped `%arg10` on fixed-frame V0/V3 programs. Only functions where `r10_escapes` is true reconstruct virtual `r10 = ctx.r10_init + depth * stack_frame_bump` at entry.
- Embedded `stack_frame_size`, `stack_frame_bump`, and `max_call_depth` as compile-time IR constants instead of loading them from `CondorCtx` on every call.

**Why we did it**:
- On x86-64, LLVM `fastcc` passes up to **6** integer arguments in GPRs (`rdi, rsi, rdx, rcx, r8, r9`). Arguments 7+ spill to the x86-64 stack at every call site.
- Previously, every `@sbpf_fn_*` took **9** fixed parameters (`ctx, r1, r2, r3, r4, r5, r10, cu, depth`), forcing 3 stack spills on every internal call even when a helper only used 1 or 2 arguments.
- Dropping dead args and `%arg10` means `ctx`, `cu_in`, `depth`, plus up to 3 live sBPF arguments fit completely in registers on 80%+ of internal calls with zero stack traffic.

---

### 4.6 Consensus-Exact CU Metering, Zero-UB Lowering, and Fault Precedence

**What we did**:
- Accumulated straight-line instruction counts (`pending_insns`) across each basic block in an SSA value (`cu_rem: i64`).
- Emitted `cu_rem -= pending_insns` and checked `cu_rem < 0` before every externally visible side effect:
  - Non-private stores (`[host_r10 + off]` and `@condor_store_*`).
  - Every syscall (flushing exact `cu_rem` into `ContextObject` before calling the syscall and reloading after).
  - Every internal call, indirect call, loop back-edge, and `EXIT`.
- On any runtime fault (`DivideByZero`, `DivideOverflow`, `CallDepthExceeded`, `AccessViolation`, `CallOutsideTextSegment`), deducted pending instructions through the faulting instruction and checked `cu_rem < 0` **first** so `ExceededMaxInstructions` takes precedence when both happen on the same instruction.
- Lowered all guest integer ops without LLVM `nsw`/`nuw` UB flags, masked shift counts (`& 63` / `& 31`), explicitly guarded division by `0` and `INT_MIN / -1`, and emitted exact 32-bit zero/sign extensions matching `SBPFVersion::explicit_sign_extension_of_results()`.

**Why we did it**:
- Solana consensus requires exact agreement on CU consumption and error variants even on failing transactions. A single stray store before CU exhaustion, or returning `DivideByZero` instead of `ExceededMaxInstructions`, produces a bank hash mismatch.
- Batching straight-line instruction counts per basic block avoids decrementing a counter on every sBPF instruction while keeping observable CU state exact at every boundary.

---

### 4.7 Pre-Resolved Syscalls and `generation()` Resync Gating

**What we did**:
- At lift time, resolved every `CALL_IMM` syscall hash once into a dense integer index (`0..N`) stored in `CondorCompiled::syscalls: Vec<usize>`.
- At runtime, `condor_syscall_trampoline` indexes directly into `syscalls[idx]` (zero `HashMap` lookup), syncs `vm.due_insn_count` and `ContextObject`, runs the `BuiltinFunction`, and compares `vm.memory().generation()` against `run_state.mem_gen`. It only calls `sync_regions_and_tlb()` when the generation changed.

**Why we did it**:
- Mainnet programs invoke syscalls hundreds of thousands of times per 100 slots. Avoiding per-call hash lookups and redundant region/TLB rebuilds removes pure runtime overhead around CPI, logging, and crypto syscalls.

---

### 4.8 Contiguous PC-Order Sharded Parallel LLVM Compilation

**What we did**:
- For programs with `> 20,000` instructions (and `>= 16` functions), split functions into `(total_insns / 16_000).clamp(2, max_shards)` LLVM IR modules (up to 24 parallel workers).
- Partitioned functions in **contiguous PC order** weighted by basic-block count (replacing an earlier longest-processing-time bin-packing sort).
- Used `-inline-threshold=100` for programs above `50,000` instructions to keep `opt` compile time and `.text` size bounded.
- Compiled all shards in parallel with `std::thread::scope` (`opt -O2` + `llc -O2 -march=x86-64 -mcpu=native -relocation-model=pic -filetype=obj`) and linked them once with `clang -shared`.

**Why we did it**:
- Single-module LLVM `-O2` on a 400k–545k instruction DeFi binary takes tens of seconds on one core. Sharding cuts wall-clock compile time to `2.5–4.9 s`.
- Earlier bin-packing scattered callers and their small Rust helper callees across different shards, which prevented intra-shard LLVM inlining and degraded `.text` locality. Rust/LLVM emits related functions near each other in `.text`, so contiguous PC-order partitioning preserves both intra-shard inlining and cache locality while keeping shard weights balanced.

---

## 5. Verification and Mainnet Benchmark Results

All measurements below come from `seashell-replay condor` on 100 consecutive mainnet slots (`470154817..=470154916`, **38,628 transactions**, **539 programs / 527 invoked**, **47,198 accounts**, `promote_cu = 10,000,000`) on an idle AMD EPYC 9275F (24-core / 48-thread, Zen 5, LLVM 18.1.3), with steady-state execution pinned to a single core (`CONDOR_PIN_CORE=12`) across **3 measured rounds (p50)**.

### Fidelity vs. Parrot JIT
- Differing outcomes / `InstructionError`: **`0`**
- Differing CU counts: **`0`**
- Differing syscall counts: **`0`**
- Differing logs: **`0`**
- Final 47,198-account state hash: **exact match** (`0xfe656fd392b00e77`)
- Online promotion: **`28 / 28`** hot programs promoted (**`0` failures, `0` timeouts**, avg **`3.25 s`**, covering **`68.5%`** of mainnet CUs)

### Speedup Progression
- **Initial Condor v1 prototype**: `1.44x` whole-chain (`1.70x` on promoted programs), `33.3M` slow MMU misses/pass, 3 timeouts.
- **Final Condor v1**:
  - **Promoted 28 programs (instructions only)**: `2323.8 ms` (Parrot) / `1950.9 ms` (Legacy) → **`824.9 ms`** (Condor T1) = **`2.82x` vs Parrot** (**`2.36x` vs Legacy**). Every single promoted program (28/28) is faster than both Parrot JIT and Legacy JIT (range: `2.38x` to `4.27x` vs Parrot).
  - **Whole-chain instructions (all 527 programs)**: `2975.2 ms` (Parrot) / `2481.0 ms` (Legacy) → **`1454.9 ms`** (Condor T0+T1) = **`2.04x` vs Parrot** (**`1.71x` vs Legacy**).
    - SBPF V0 instructions: **`2.13x` vs Parrot** (`1.75x` vs Legacy).
    - SBPF V3 instructions: **`1.66x` vs Parrot** (`1.58x` vs Legacy).
  - **Total execution (instructions + syscalls)**: `4664.9 ms` (Parrot) / `4145.9 ms` (Legacy) → **`3074.4 ms`** = **`1.52x` vs Parrot** (**`1.35x` vs Legacy**).

### Representative Promoted Programs (p50 Instruction Time)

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

## 6. What Remains for Stage 2 and Stage 3

- **Stage 2 (Tier 2 Speculative Specialization)**: Collect online `(discriminator, account shape)` feedback on hot Tier 1 programs, prune dead handlers via SCCP/SimplifyCFG, add per-account `!noalias` metadata and sound writable `data_len` assumptions, and compile specialized `-O3` paths with pre-side-effect cold deopt to Parrot.
- **Stage 3 (Production Agave Hardening)**: Move LLVM compilation off replay threads into an async background `seccomp-bpf` worker process that returns plain relocatable object bytes, validate relocations against an explicit allowlist, install into a strict `PROT_READ | PROT_EXEC` (W^X) code arena, and publish via `ArcSwap` in Agave's `ProgramCache`.
