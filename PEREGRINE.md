# Peregrine (Tier 2) Implementation Guide

This document explains how Peregrine works. It describes the three-tier execution stack, each component we built, why we designed it that way, and the measured results on Solana mainnet replay.

---

## 1. What Peregrine Is

Peregrine is the **Tier 2** feedback-guided speculative specializing JIT inside `solana-sbpf` (`src/condor/peregrine.rs`), completing a three-tier execution stack analogous to V8:

| Tier | Engine | V8 Analog | Compilation Model |
|---|---|---|---|
| **Tier 0** | **Parrot** | Sparkplug | Instant copy-and-patch baseline JIT (cold programs) |
| **Tier 1** | **Condor** | Maglev | Whole-program static LLVM `-O2` JIT (warm programs, `>= 10M` CU) |
| **Tier 2** | **Peregrine** | TurboFan | Per-`(discriminator, input-shape)` PGO specializing LLVM `-O3` JIT (hot handlers) |

Peregrine watches hot programs while they run in Condor Tier 1, identifies the hottest instruction discriminators, traces a tiny 8-invocation sample window with the exact sBPF interpreter, and compiles a single-module LLVM `-O3` specialization for **only the hot functions** (`3%–40%` of the ELF) with:

- **Input-shape entry guards** (`Exact`, `Prefix + FixedTail`, or `Disc`) and sound LLVM `llvm.assume` constant injection on `MM_INPUT_START`.
- **Profile-Guided Monomorphic Bucket Specialization** (TurboFan-style LoadIC/StoreIC for sBPF virtual memory) with disjoint `!alias.scope` / `!noalias` metadata per VM bucket.
- **Cross-call `ptr` stack unification** (zero `inttoptr` on escaping V0 stack frames, constant `r10_init`, and invariant stack metadata so caller stack stores forward into inlined callees in registers).
- **Exact PGO `!prof` branch weights**, **`.rodata` constant folding**, and **zero-recompilation cold delegation** to Condor Tier 1 for unexecuted error/panic/rare functions.

Like Condor Tier 1, Peregrine is **100% consensus-exact**. Every normal exit, syscall, CPI realloc, CU exhaustion, and runtime fault produces the exact same outcome, CU count, syscall count, log output, and account state as Parrot JIT and the sBPF interpreter.

---

## 2. How Peregrine Integrates Into `solana-sbpf`

Peregrine lives primarily in `src/condor/peregrine.rs` and plugs into three existing files with minimal surface area:

### `src/condor/mod.rs` — Shared Lifter & Tier 1 Cold Delegation
- Added `pub peregrine: peregrine::PeregrineSlot` inside `CondorSlot`.
- Extended `CondorCtx` with two Tier 1 delegation fields (`17: tier1_fn_ptrs`, `18: tier1_call_reg_fn`). When Peregrine is enabled, Condor Tier 1 exports `@condor_fn_ptrs` (a table of every Tier 1 `@sbpf_fn_*` function pointer) and `@condor_call_reg_ptr` from shard 0, and saves its decoded metadata (`LiftedMeta`) on `CondorCompiled`.
- Added optional `Option<&mut peregrine::PeregrineEmitCtx>` hooks in `emit_function()` and `emit_internal_call()` for `.rodata` constant folding, PGO branch weights, monomorphic bucket fast-paths, cross-call `ptr` stack unification, and cold Tier 1 delegation.
- Enforced canonical bucket starts (`MM_STACK_START`, `MM_HEAP_START`, `MM_INPUT_START`) in `populate_regions_and_tlb()` (any non-canonical region falls back cleanly to `ctx.tlb`) and removed duplicate `CondorCtx` zeroing.

### `src/vm.rs` — Three-Tier Dispatch Loop
Inside `ExecutionMode::ParrotJit` in `EbpfVm::execute_program()`:
1. **Tier 2 (Peregrine)**: If Condor Tier 1 is ready and Peregrine is enabled, call `executable.condor.peregrine.try_dispatch(...)`. On a guard match, invoke the specialized Tier 2 artifact directly.
2. **PGO Sampling Window**: If a discriminator is currently sampling (8 invocations), `try_pgo_sample(...)` runs the exact `Interpreter::step()` loop to record hot functions, indirect call targets, branch counts, memory bucket profiles, and input shapes.
3. **Tier 1 (Condor)**: Fall through to `condor_prog.invoke(...)` and record lightweight discriminator feedback outside `ProgramRunTimer`.
4. **Tier 0 (Parrot)**: Run Parrot JIT for cold programs until they cross Condor's promotion threshold.

### `crates/seashell-replay/src/condor_bench.rs` — 4-Way Benchmark & Warm Fidelity Pass
- Added `PEREGRINE=1` mode, `PEREGRINE_SHAPE_REPORT=1` input-shape profiler, Peregrine specialization telemetry table, a full warm 38,628-tx Tier 2 fidelity pass (`[2b/3]`), and a same-process 4-way pinned timing harness comparing **Legacy JIT**, **Parrot (T0)**, **Condor (T0+T1)**, and **Peregrine (T0+T1+T2)** back-to-back.

---

## 3. End-to-End Tier 2 Lifecycle

1. **Mainnet Feedback Collection (`FeedbackState`)**:
   While a program runs in Tier 1, `fast_extract_disc()` parses the ABI::V1 header at `MM_INPUT_START` in ~15 ns (zero heap allocations, handles up to 255 accounts) to locate `ix_data_off`, `ix_data_len`, and the first 8 bytes of instruction data. `FeedbackState` auto-infers the program's discriminator width `W ∈ {0, 1, 4, 8}` (e.g., `1B` for SPL Token-2022 and Associated Token, `8B` for Anchor/DeFi programs, `0B` for empty-data instructions) and accumulates CU per discriminator.
2. **Candidate Promotion**:
   Once a program accumulates `PEREGRINE_PROG_CU` (default `8M` CU) in Tier 1 and a discriminator reaches `PEREGRINE_CAND_CU` (default `3M` CU) (up to `PEREGRINE_MAX_SPECS`, default `4` specs per program), `PeregrineSlot` opens an 8-call sampling window (`PEREGRINE_SAMPLE_CALLS = 8`).
3. **Exact PGO Tracing (`try_pgo_sample`)**:
   Over 8 matching invocations, Peregrine runs the exact `Interpreter::step()` loop (with zero modifications to `src/interpreter.rs`) and records:
   - `hot_fns`: exact set of internal functions entered.
   - `hot_call_reg_targets`: exact indirect `CALL_REG` targets taken.
   - `branch_counts`: exact `(taken, not_taken)` counts per conditional branch PC.
   - `mem_buckets`: per-PC `(bucket_bitmask, dynamic_count)` of every non-`r10` load and store.
   - `ParsedInput`: full ABI::V1 header metadata across all 8 samples.
4. **Invariant Guard Synthesis (`build_invariant_guard`)**:
   Intersects the 8 `ParsedInput` samples to build the strongest sound entry guard (`Exact`, `Prefix + FixedTail`, or `Disc`). Each account field (`packed_hdr_u64`, `owner`, `rent_epoch`) is guarded independently so one varying field (such as a differing `rent_epoch` or signer flag) does not throw away fixed account offsets or `FixedTail` (`ix_data_off`, `ix_data_len`, `disc`, `program_id`).
5. **Hot-Only Single-Module Compilation (`compile_peregrine_spec`)**:
   Lifts **only `hot_fns`** into one LLVM module, runs `opt -passes=default<O3>` (or `O2` when `hot_fns > 160` to bound compile time and `.text` size on giant handlers) + `llc -O3 -mcpu=native` + `clang -shared`, opens it with `dlopen`, and publishes a new `Arc<PeregrineTable>` atomically into `PeregrineSlot::table_ptr` (retiring old tables safely without freeing in-flight code).
6. **Lock-Free Steady-State Dispatch (`try_dispatch`)**:
   Loads `table_ptr` (`Acquire`), runs `fast_dispatch_input_slice()` + `fast_extract_disc()`, checks the compact guard list (at most 4 specs), and invokes the matching `@condor_entry` directly. Any non-matching discriminator or non-standard shape falls through seamlessly to Condor Tier 1.

---

## 4. What We Built and Why (Key Optimizations & Lessons Learned)

### 4.1 Why `inlinehint` on a 4-Way-Switch MMU Failed — and How PGO Monomorphic Bucket Specialization Solved It

**What happened in Prototype 1**:
- Our first Peregrine prototype tried to expose `ptr` + `!alias.scope` to LLVM by putting `inlinehint` on `@condor_load_*` / `@condor_store_*` containing a 4-way `switch` (`input`, `stack`, `heap`, `.rodata`).
- That worked on tiny specs (`pfee`, `19` fns, `106 KB` `.text`, `3.39x`), but **bloated `.text` by 3x–4x** on big DeFi programs (`pAMM` hit `1.03 MB` per spec × 4 specs = `4.0 MB` — larger than all 787 Tier 1 functions combined!), thrashing L1i/L2 and causing regressions (`pAMM` `180 ms` → `320 ms`).
- Switching the 4-way-switch MMU to `noinline` eliminated `.text` bloat, but introduced unpredictable branch mispredicts inside the shared 4-way `switch` AND prevented LLVM from seeing through `@condor_load_*` to propagate `llvm.assume` constants.

**What we built instead (PGO Monomorphic Bucket Specialization)**:
- In real Rust/Anchor/SPL Solana programs, nearly every hot `LDX`/`STX`/`ST` PC accesses **one single VM bucket** (`input`, `heap`, `stack`, or `.rodata`).
- Using `PgoTrace::mem_buckets`, Peregrine specializes each hot monomorphic memory PC into a **tiny 1-bucket inline fast-path**:
  ```llvm
  ; Example: monomorphic Bucket 4 (input) load — ONE compare checks BOTH bucket AND bounds!
  %off  = sub i64 %addr, 17179869184                 ; constant MM_INPUT_START (no ctx load!)
  %lim  = call i64 @llvm.usub.sat.i64(i64 %lr, i64 7)
  %ok   = icmp ult i64 %off, %lim                    ; wraps >= 2^32 for ANY other bucket!
  br i1 %ok, label %hit, label %miss, !prof !1
  hit:
  %hptr = getelementptr inbounds i8, ptr %ha, i64 %off
  %raw  = load i64, ptr %hptr, align 1, !alias.scope !14, !noalias !24
  ```
- **Why this single unsigned compare is 100% sound**: Every canonical VM bucket has `len <= 2^32`. If `%addr` belongs to any other bucket (`B' != B`), `%addr - (B << 32)` wraps to `>= 2^32 >= %lim` (and if bucket `B` is unmapped, `%lim == 0` so `ult 0` is always false), sending execution to the `cold` fallback (`noinline @condor_load_*` / `@condor_store_*`, which uses Condor Tier 1's fast single-indexed-lookup `regions[ridx]` table).
- For stores, `%not_oom = icmp sge i64 %c1, 0` is combined via `and i1 %not_oom, %ok` into **one single fast-path branch**, preserving exact OOM semantics before every visible store.
- **What LLVM `-O3` unlocks automatically**:
  1. Disjoint `!alias.scope`/`!noalias` scopes (`!10` ctx, `!11` ro + `!invariant.load !30`, `!12` stk, `!13` heap, `!14` inp) let LICM hoist base pointers and region lengths out of loops into registers.
  2. Constant `vm_start` (`2 << 32`, `3 << 32`, `4 << 32`) turns `[base + 0/8/16/24]` into disp8 addressing, merges adjacent bounds checks, and auto-vectorizes 32-byte Pubkey comparisons/copies into AVX2 instructions.
  3. Bucket-4 loads at guarded offsets see `llvm.assume` constants directly in the IR, folding `deserialize()` headers, discriminator switches, and owner checks into compile-time constants.
  4. Cold and polymorphic ops keep calling compact `noinline` `@condor_load_*` / `@condor_store_*` — zero `.text` bloat on cold paths.

---

### 4.2 Sound `llvm.assume` Input Specialization

**What we did**:
- At `@condor_entry`, after `try_dispatch()` verifies the `PeregrineGuard` bytes on `MM_INPUT_START`, Peregrine emits:
  - `llvm.assume(r4.vm_start == MM_INPUT_START)`, `llvm.assume(r4.len_r >= min_buf_len)`, `llvm.assume(r4.len_w >= min_buf_len)`.
  - `llvm.assume(load %inp[off] == const)` for every guarded field (`num_accounts`, account `dup`/flags/`owner`/`data_len`/`rent_epoch`, `ix_data_len`, discriminator bytes, and `program_id`).
  - Constant `r1 = MM_INPUT_START` passed into `@sbpf_fn_<entry_pc>`.

**Why it is 100% sound even for writable accounts (`set_data_len`, lamport updates, data mutations)**:
- We deliberately do **not** mark bucket 4 loads as `!invariant.load`.
- Under LLVM's MemorySSA and GVN rules, `load + llvm.assume(icmp eq ...)` on a writable pointer `%inp` only asserts the value **at entry before any store**. Any subsequent store to `%inp` (or any `@condor_syscall` / CPI) kills the assumed value for later loads, while LLVM forwards the entry constant through all read-only deserialization, discriminator dispatch, and owner validation code beforehand — emitting **zero** machine instructions for the assume loads themselves.

---

### 4.3 Cross-Call `ptr` Stack Unification (Round 2)

**What we did**:
- In Condor Tier 1, 80%–93% of Rust functions have `r10_escapes = true` (because they pass stack pointers like `r1 = r10 - 64` to helpers), and `%host_r10` was materialized via `inttoptr i64 (ctx.stack_host_base + (depth + 1) * 4096) to ptr`, while virtual `r10` loaded `ctx.r10_init` dynamically.
- In Peregrine Tier 2, `fast_dispatch_input_slice()` verifies in one pass that `vm.registers[10] == MM_STACK_START + stack_frame_size` and `regions[2]` is mutable with `len >= max_call_depth * stack_frame_size`.
- `emit_function()` then:
  1. Computes `%host_r10 = getelementptr inbounds i8, ptr %s2_ha, i64 %hoff` directly from `ctx.regions[2].host_addr` (zero `inttoptr`, exact same SSA base pointer as monomorphic bucket-2 accesses, tagged `!invariant.load !30`).
  2. Computes virtual `r10 = (MM_STACK_START + stack_frame_size) + depth * stack_frame_bump` from a compile-time constant.
  3. Assumes `regions[2].len_{r,w} >= max_call_depth * stack_frame_size` at `@condor_entry`.

**Why it matters**:
- When LLVM inlines a callee receiving `r1 = r10 - k` from its caller, `%off = (0x2_0000_1000 + depth * 8192 - k) - 0x2_0000_0000` folds to a constant, the V0 gapped-stack gap check and bounds check fold to `true` (deleted), and `%hptr` matches the caller's `%host_r10 - k` pointer identically — enabling **cross-call store-to-load forwarding and dead store elimination in registers**.

---

### 4.4 Hot-Only Lifting + Zero-Recompilation Cold Delegation to Condor Tier 1

**What we did**:
- Peregrine lifts only the functions actually reached during the 8-sample trace (`hot_fns`: e.g. `19/586 = 3%` on `pfee`, `33/544 = 6%` on `TokenzQd`, `128/787 = 16%` on `pAMM`).
- Every direct call to a cold function (`!hot_fns.contains(target)`) loads `ctx.tier1_fn_ptrs[func_idx]` and emits `call fastcc %FnRet %fn(...) cold`.
- Every `CALL_REG` switches over `hot_call_reg_targets` as direct local calls and delegates unseen targets to `ctx.tier1_call_reg_fn` (`cold`).

**Why we did it**:
- Single-module `-O3` on a `250k–400k` instruction DeFi binary would take 30–60+ seconds. Lifting only the 3%–20% hot slice keeps average Tier 2 compile time at **`4.6 s`** while letting LLVM inline aggressively across the entire hot call graph in one module — with 100% sound fallback to already-compiled Tier 1 native code if an uncommon error path executes later.

---

### 4.5 PGO Hotness Thresholding and Large-Spec Guard

- `PgoTrace::mem_buckets` tracks dynamic hit counts alongside bucket bitmasks. In large functions (`> 40` basic blocks), Peregrine only inlines non-input monomorphic accesses that executed multiple times (`>= 2` for flat buckets, `>= 4` for V0 gapped stack).
- Specs with `> 160` hot functions automatically compile with `opt -passes=default<O2>` instead of `O3`. This cut giant specs like `DF1ow` from `2.14 MB / 20.5 s` down to `1.40 MB / 12.7 s` while keeping normal hot specs on `-O3`.

---

## 5. Verification and Mainnet 4-Way Benchmark Results

All measurements below come from a single same-process 4-way benchmark run of `seashell-replay condor` on 100 consecutive mainnet slots (`470154817..=470154916`, **38,628 transactions**, **539 programs / 527 invoked**, **47,198 accounts**, `promote_cu = 10,000,000`, `PEREGRINE=1`, `PEREGRINE_PROG_CU=8,000,000`, `PEREGRINE_CAND_CU=3,000,000`, `PEREGRINE_MAX_SPECS=4`) on an idle AMD EPYC 9275F (24c/48t, Zen 5, LLVM 18.1.3), pinned to core 12 (`CONDOR_PIN_CORE=12`) across **3 measured rounds (p50)**.

### Fidelity vs. Parrot JIT (Cold-Start + Full Warm Tier 2 Pass)
- Differing outcomes / `InstructionError`: **`0`**
- Differing CU counts: **`0`**
- Differing syscall counts: **`0`**
- Differing logs: **`0`**
- Final 47,198-account state hash: **EXACT MATCH** (`0xfe656fd392b00e77`)
- Online promotion: **`28 / 28`** Tier 1 programs + **`44`** Peregrine Tier 2 specs across **20** hot programs (**`0` compile failures/timeouts**, avg `4.64 s/spec`, capturing **`75.5%`** of all Tier 1 CUs / **`2,485.1M`** CU).

### Aggregate 4-Way Execution Results (3-Round p50)

| Scope | Legacy JIT | Parrot (T0) | Condor (T0+T1) | **Peregrine (T0+T1+T2)** | **T2 vs T0** | **T2 vs Legacy** | **T2 vs T1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Whole-chain instructions (527 progs)** | 2,590.0 ms | 3,031.8 ms | 1,497.9 ms | **1,276.6 ms** | **2.37x** | **2.03x** | **1.17x** |
| **Promoted 28 programs (instructions)** | 2,045.1 ms | 2,360.4 ms | 851.5 ms | **621.2 ms** | **3.80x** | **3.29x** | **1.37x** |
| **Peregrine 20 programs (instructions)** | 1,910.0 ms | 2,194.8 ms | 787.9 ms | **556.9 ms** | **3.94x** | **3.43x** | **1.41x** |
| **SBPF V0 instructions (174,416 runs)** | 2,293.1 ms | 2,715.4 ms | 1,291.0 ms | **1,074.1 ms** | **2.53x** | **2.13x** | **1.20x** |
| **SBPF V3 instructions (17,024 runs)** | 262.4 ms | 274.3 ms | 166.3 ms | **160.3 ms** | **1.71x** | **1.64x** | **1.04x** |
| **Total execution (insns + syscalls)** | 4,400.4 ms | 4,871.8 ms | 3,261.7 ms | **3,047.2 ms** | **1.60x** | **1.44x** | **1.07x** |

### Per-Program 4-Way Results (Top Peregrine Tier 2 Programs, 3-Round p50 Instruction Time)

| Program | Ver | Runs | Legacy JIT | Parrot (T0) | Condor (T1) | **Peregrine (T2)** | **T2 vs T0** | **T2 vs Legacy** | **T2 vs T1** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pfeeUxB6...VojVZ` | V0 | 4,593 | 49.12 ms | 53.77 ms | 17.87 ms | **7.01 ms** | **7.67x** | **7.00x** | **2.55x** |
| `goonuddt...URSLE` | V0 | 323 | 31.05 ms | 33.59 ms | 7.45 ms | **6.24 ms** | **5.39x** | **4.98x** | **1.19x** |
| `ATokenGP...A8knL` | V0 | 18,008 | 217.29 ms | 251.01 ms | 83.65 ms | **51.80 ms** | **4.85x** | **4.19x** | **1.61x** |
| `pAMMBay6...MfXEA` | V0 | 10,485 | 504.35 ms | 560.16 ms | 186.62 ms | **117.18 ms** | **4.78x** | **4.30x** | **1.59x** |
| `TokenzQd...PxuEb` | V0 | 41,921 | 173.90 ms | 207.42 ms | 69.03 ms | **47.83 ms** | **4.34x** | **3.64x** | **1.44x** |
| `LBUZKhRx...aPwxo` | V0 | 4,681 | 145.90 ms | 176.19 ms | 67.80 ms | **40.59 ms** | **4.34x** | **3.59x** | **1.67x** |
| `SCoRcH8c...xx3mqn` | V0 | 418 | 9.80 ms | 12.30 ms | 4.34 ms | **2.86 ms** | **4.31x** | **3.43x** | **1.52x** |
| `whirLbMi...ctyCc` | V0 | 1,122 | 94.10 ms | 112.07 ms | 40.13 ms | **27.52 ms** | **4.07x** | **3.42x** | **1.46x** |
| `CAMMCzo5...rWqK` | V0 | 981 | 86.75 ms | 106.69 ms | 38.56 ms | **27.91 ms** | **3.82x** | **3.11x** | **1.38x** |
| `fxckso1g...vSSzA` | V0 | 499 | 5.09 ms | 5.99 ms | 2.72 ms | **1.69 ms** | **3.55x** | **3.02x** | **1.61x** |
| `cpamdpZC...1sGG` | V0 | 2,624 | 49.38 ms | 61.31 ms | 23.05 ms | **18.13 ms** | **3.38x** | **2.72x** | **1.27x** |
| `6EF8rrec...EwF6P` | V0 | 4,526 | 218.01 ms | 258.80 ms | 96.67 ms | **77.72 ms** | **3.33x** | **2.81x** | **1.24x** |
| `JUP6LkbZ...VTaV4` | V0 | 4,081 | 64.84 ms | 77.92 ms | 29.98 ms | **25.48 ms** | **3.06x** | **2.54x** | **1.18x** |
| `EtrnLzgb...1cjWih` | V3 | 3,671 | 101.89 ms | 100.66 ms | 41.30 ms | **33.65 ms** | **2.99x** | **3.03x** | **1.23x** |

---

## 6. Runtime Configuration (Environment Variables)

| Variable | Default | Purpose |
|---|---|---|
| `PEREGRINE=1` | off | Enable Peregrine Tier 2 feedback, PGO sampling, and specialization |
| `PEREGRINE_PROG_CU` | `8000000` | Minimum Tier 1 CUs before a program considers Tier 2 promotion |
| `PEREGRINE_CAND_CU` | `3000000` | Minimum CUs for a single discriminator to trigger PGO sampling |
| `PEREGRINE_MAX_SPECS` | `4` | Maximum Tier 2 specializations compiled per program |
| `PEREGRINE_SAMPLE_CALLS` | `8` | Interpreter PGO sample count per candidate discriminator |
| `PEREGRINE_MONO_MEM` | `1` | Set to `0` to disable PGO monomorphic bucket inline fast-paths |
| `PEREGRINE_INLINE_V0_STK` | `1` | Set to `0` to disable inline V0 gapped-stack monomorphic fast-paths |
| `PEREGRINE_OPT_LEVEL` | `O3` (`O2` if `>160` fns) | Override LLVM `opt` pipeline level for Tier 2 modules |
| `PEREGRINE_SHAPE_REPORT=1` | off | Print mainnet ABI::V1 discriminator and account-shape coverage stats |

---

## 7. What Remains for Production Hardening (Stage 3)

- **Asynchronous background compilation**: Move both Condor Tier 1 and Peregrine Tier 2 LLVM compilations off replay threads into a background `seccomp-bpf` worker pool so slot replay never pauses during promotion.
- **W^X arena & relocation validator**: Return plain relocatable `.o` bytes from the worker, validate relocations against an explicit allowlist, install into a strict `PROT_READ | PROT_EXEC` arena (replacing `dlopen`), and publish into Agave's `ProgramCache` via `ArcSwap`.
- **Optional feedback-vector persistence**: Cache hot discriminator specs keyed by `(program_elf_hash, disc, guard_hash)` across validator restarts so hot mainnet programs start in Tier 2 immediately.
