# Peregrine (Tier 2) Implementation Guide

This document explains how **Peregrine** (Tier 2 of the **Aviary** three-tier execution stack in `solana-sbpf`) works. It describes each component we built, why we designed it that way, how we extended it for **Agave 5.0 direct mapping** on `solana-sbpf 0.32.0`, and the measured results on both offline 100-slot replay and live Solana mainnet validator traffic.

---

## 1. What Peregrine Is

Peregrine is the **Tier 2** feedback-guided speculative specializing JIT inside `solana-sbpf` (`src/aviary/peregrine.rs`), completing a three-tier execution stack analogous to V8:

| Tier | Engine | V8 Analog | Compilation Model |
|---|---|---|---|
| **Tier 0** | **Parrot** | Sparkplug | Instant copy-and-patch baseline JIT (cold programs) |
| **Tier 1** | **Condor** | Maglev | Async whole-program static LLVM `-O2` JIT (warm programs) |
| **Tier 2** | **Peregrine** | TurboFan | Async per-`(discriminator, input-shape)` PGO specializing LLVM `-O3` JIT (hot handlers) |

Peregrine watches hot programs while they run in Condor Tier 1, identifies the hottest compute-heavy instruction discriminators, traces a tiny 8-invocation sample window with the exact sBPF interpreter, and compiles a single-module LLVM `-O3` specialization off-thread for **only the hot functions** (`3%–40%` of the ELF) with:

- **Input-shape & Direct-Mapped entry guards** (`Exact`, `Prefix + FixedTail`, `Disc`, or Agave 5.0 `DirectMapped`) with sound `llvm.assume` constant injection on single-region inputs and full CoW safety on direct-mapped inputs.
- **Profile-Guided Monomorphic Bucket Specialization** (TurboFan-style LoadIC/StoreIC for sBPF virtual memory) with disjoint `!alias.scope` / `!noalias` metadata per VM bucket.
- **Cross-call `ptr` stack unification** (zero `inttoptr` on escaping stack frames, constant `r10_init`, and invariant stack metadata so caller stack stores forward into inlined callees in registers).
- **Exact PGO `!prof` branch weights**, **`.rodata` constant folding**, and **zero-recompilation cold delegation** to Condor Tier 1 for unexecuted error/panic/rare functions.

Like Condor Tier 1, Peregrine is **100% consensus-exact**. Every normal exit, syscall, CPI realloc, direct-mapping CoW clone, CU exhaustion, and runtime fault produces the exact same outcome, CU count, syscall count, log output, and account state as Parrot JIT and the sBPF interpreter.

---

## 2. How Peregrine Integrates Into `solana-sbpf 0.32.0`

Peregrine lives in `src/aviary/peregrine.rs` and plugs into `src/aviary/mod.rs`, `src/aviary/condor.rs`, and `src/vm.rs`:

### `src/aviary/mod.rs` — Unified Async Compiler Pool & Live A/B Router
- Hosts the bounded `aviary-cc-*` background worker threads shared by Tier 1 (`CompileJob::Tier1`) and Tier 2 (`CompileJob::Tier2`).
- `submit_tier2()` ships a `Send + 'static` `ProgramSnapshot`, `Arc<CondorSlot>`, `Arc<CondorCompiled>`, `PeregrineGuard`, and merged `PgoTrace` off the replay thread and atomically publishes the compiled specialization via `slot.peregrine.publish_spec(...)`.
- Provides `select_ab_tier()` and `AviaryExecInfo` so Agave's `program-runtime/src/aviary_ab.rs` can benchmark Parrot T0, Condor T1, and Peregrine T2 simultaneously on live mainnet slots.

### `src/aviary/condor.rs` — Shared Lifter & Tier 1 Cold Delegation
- Embeds `pub peregrine: peregrine::PeregrineSlot` inside `CondorSlot` (stored as `Arc<CondorSlot>` on `Executable<C>`).
- Extends `CondorCtx` with two Tier 1 delegation fields (`17: tier1_fn_ptrs`, `18: tier1_call_reg_fn`). When Peregrine is enabled, Condor Tier 1 exports `@condor_fn_ptrs` and `@condor_call_reg_ptr` from shard 0 and saves its decoded metadata (`LiftedMeta`) on `CondorCompiled`.
- Exposes `Option<&mut peregrine::PeregrineEmitCtx>` hooks in `emit_function()` and `emit_internal_call()` for `.rodata` constant folding, PGO branch weights, monomorphic bucket fast-paths (gated by `allow_input_mono` for direct mapping), cross-call `ptr` stack unification, and cold Tier 1 delegation.
- Enforces canonical bucket starts (`MM_STACK_START`, `MM_HEAP_START`, `MM_INPUT_START`) in `populate_regions_and_tlb()`.

### `src/vm.rs` — Three-Tier Dispatch Loop
Inside `ExecutionMode::Jit` in `EbpfVm::execute_program()`:
1. **Tier 2 (Peregrine)**: If Condor Tier 1 is ready, `ab_max_tier >= 2`, and Peregrine is enabled, call `executable.condor.peregrine.try_dispatch(...)`. On a guard match, invoke the specialized Tier 2 artifact directly and update lock-free per-spec `AtomicU64` hit counters.
2. **PGO Sampling Window**: If a discriminator is currently sampling (default 8 invocations), `try_pgo_sample(...)` runs the exact `Interpreter::step()` loop to record hot functions, indirect call targets, branch counts, memory bucket profiles, and input shapes.
3. **Tier 1 (Condor)**: Fall through to `condor_prog.invoke(...)`. Only if `peregrine.wants_feedback()` returns `true` (a 1-atomic-load lock-free gate that samples 1-in-8 during warmup and immediately returns `false` once `max_specs` is reached or on tiny-CU programs) does it extract the discriminator and record feedback.
4. **Tier 0 (Parrot)**: Runs cold programs (and A/B baseline arms) until Condor promotes them.

---

## 3. End-to-End Tier 2 Lifecycle

1. **Sampled Feedback Collection (`FeedbackState`)**:
   While a program runs in Tier 1 (and `wants_feedback()` is true — 1-in-8 sampling in async production mode, scaling `(calls, cu)` by `8`), `fast_extract_disc_from_vm()` extracts the discriminator in O(1) (~3–15 ns, zero allocations) from either Agave 5.0's direct-mapped `vm.registers[2]` (`instruction_data_offset`) or a single-region `MM_INPUT_START` buffer. `FeedbackState` auto-infers discriminator width `W ∈ {0, 1, 4, 8}` (`1B` for SPL Token-2022 / Associated Token, `8B` for Anchor / DeFi programs, `0B` for empty-data instructions) and accumulates CU per discriminator.
2. **Candidate Promotion & Tiny-CU Gate**:
   Once a program accumulates `PEREGRINE_PROG_CU` and a discriminator reaches `PEREGRINE_CAND_CU` (with `>= 8%` CU share and **`>= 1,000` avg CU/call** in async mode, preventing ultra-tiny ~118-CU calls like SPL Token `Transfer` from paying unnecessary T2 dispatch/L1i overhead), `PeregrineSlot` opens an 8-call sampling window (`PEREGRINE_SAMPLE_CALLS`, overrideable via `AVIARY_T2_SAMPLE_CALLS`). Consistently tiny-CU programs (`>= 512` calls with `< 800` avg CU/call) flip `feedback_done = true` permanently so they pay zero feedback overhead.
3. **Exact PGO Tracing (`try_pgo_sample`)**:
   Over 8 matching invocations, Peregrine runs the exact `Interpreter::step()` loop (zero modifications to `src/interpreter.rs`) and records:
   - `hot_fns`: exact set of internal functions entered.
   - `hot_call_reg_targets`: exact indirect `CALL_REG` targets taken.
   - `branch_counts`: exact `(taken, not_taken)` counts per conditional branch PC.
   - `mem_buckets`: per-PC `(bucket_bitmask, dynamic_count)` of every non-`r10` load and store.
   - `ParsedInput` (when single-region) or `DirectMapped` flag (when multi-region direct-mapped).
4. **Invariant Guard Synthesis (`build_invariant_guard` / `GuardKind::DirectMapped`)**:
   - On single-region inputs (`seashell-replay`), intersects the 8 `ParsedInput` samples to build the strongest sound entry guard (`Exact`, `Prefix + FixedTail`, or `Disc`) with independent per-account field guards.
   - On Agave 5.0 multi-region direct-mapped inputs, synthesizes `GuardKind::DirectMapped` guarding `(ix_data_len, disc8)` directly via `r2`.
5. **Async Hot-Only Single-Module Compilation (`compile_peregrine_spec_from_snapshot`)**:
   On a background `aviary-cc-*` worker thread, lifts **only `hot_fns`** into one LLVM module, runs `opt -passes=default<O3>` (or `O2` when `hot_fns > 160` to bound compile time and `.text` size on giant handlers) + `llc -O3 -mcpu=native` + `clang -shared`, opens it with `dlopen`, and publishes a new `Arc<PeregrineTable>` atomically into `PeregrineSlot::table_ptr` (retiring old tables safely without freeing in-flight code). Once `specs.len() >= max_specs`, `feedback_done` flips to `true`.
6. **O(1) Lock-Free Steady-State Dispatch (`try_dispatch`)**:
   Loads `table_ptr` (`Acquire`). For `GuardKind::DirectMapped` (100% of Agave 5.0 specs), jumps straight to the O(1) direct-mapped path: verifies stack via `regions[2]` directly (no region scan), reads `ix_data_len` and `disc8` at `r2` from the last bucket-4 region, matches the compact guard list (at most 4 specs), and invokes `@condor_entry` directly. Hit accounting updates per-spec `AtomicU64` counters lock-free (syncing to the global telemetry vec only 1-in-256 hits).

---

## 4. Key Optimizations & Architectural Decisions

### 4.1 Agave 5.0 Direct-Mapping Support (`GuardKind::DirectMapped`)
In Agave 5.0 (`program-runtime/src/serialization.rs`), program input bucket 4 (`MM_INPUT_START`) is **always** direct-mapped into multiple `MemoryRegion`s (serialized headers plus one region per account data buffer for copy-on-write mutation), and Agave passes `vm.registers[2] = instruction_data_offset` (the exact bucket-4 VM address of `instruction_data`, with `ix_data_len: u64` at `r2 - 8`).

- **Fast O(1) discriminator extraction (`fast_extract_disc_from_vm`)**: Reads `ix_data_len` at `r2 - 8` and up to 8 discriminator bytes at `r2` from the bucket-4 region containing `r2` (typically `regions.last()`), falling back to `single_input_region_slice` for non-direct-mapped harnesses.
- **Sound CoW preservation (`allow_input_mono = false`)**: Because bucket 4 spans multiple `MemoryRegion`s (and writes to an account data buffer can trigger `TransactionContext::handle_access_violation` to clone an account CoW), `GuardKind::DirectMapped` sets `allow_input_mono = false` and omits single-region `llvm.assume` loads on `regions[4]`. All bucket-4 accesses route cleanly through `ctx.regions[4]` + `ctx.tlb` + `handle_access_violation`, while Peregrine still applies full PGO `hot_fns` `-O3` aggressive inlining, `!prof` branch weights, `.rodata` constant folding, cross-call `ptr` stack unification, monomorphic stack/heap/`.rodata` inline fast-paths, and Tier 1 cold delegation.

### 4.2 Profile-Guided Monomorphic Bucket Specialization
In real Rust/Anchor/SPL Solana programs, nearly every hot `LDX`/`STX`/`ST` PC accesses **one single VM bucket** (`input`, `heap`, `stack`, or `.rodata`). Rather than inlining a bloated 4-way-switch MMU (which blew up `.text` 3x–4x on DeFi programs), Peregrine uses `PgoTrace::mem_buckets` to specialize each hot monomorphic memory PC into a tiny 1-bucket inline fast-path:

```llvm
; Example: monomorphic bucket load — ONE unsigned compare checks BOTH bucket AND bounds!
%off  = sub i64 %addr, 17179869184                 ; constant bucket start (no ctx load!)
%lim  = call i64 @llvm.usub.sat.i64(i64 %lr, i64 7)
%ok   = icmp ult i64 %off, %lim                    ; wraps >= 2^32 for ANY other bucket!
br i1 %ok, label %hit, label %miss, !prof !1
hit:
%hptr = getelementptr inbounds i8, ptr %ha, i64 %off
%raw  = load i64, ptr %hptr, align 1, !alias.scope !14, !noalias !24
```

- **Why 100% sound**: Every canonical VM bucket has `len <= 2^32`. Any address from another bucket wraps `%off >= 2^32 >= %lim` (and unmapped buckets have `%lim == 0`), cleanly taking the `cold` `noinline` `@condor_load_*` / `@condor_store_*` fallback. Stores combine `%not_oom = icmp sge i64 %c1, 0` via `and i1 %not_oom, %ok` to preserve exact OOM semantics before every visible store.
- **What LLVM `-O3` unlocks**: Disjoint `!alias.scope`/`!noalias` per bucket (`!10` ctx, `!11` ro + `!invariant.load`, `!12` stk, `!13` heap, `!14` inp) enables LICM hoisting of base pointers/lengths, disp8 addressing, merged bounds checks, and AVX2 vectorization of 32-byte Pubkey comparisons/copies. Cold and polymorphic ops stay compact `noinline` calls.

### 4.3 Sound `llvm.assume` Input Specialization (Single-Region Guards)
On single-region guards (`Exact`, `Prefix + FixedTail`, `Disc`), `@condor_entry` emits `llvm.assume` assertions for `r4.vm_start == MM_INPUT_START`, `r4.len_{r,w} >= min_buf_len`, and every guarded header/discriminator/owner/`program_id` byte — deliberately **without** `!invariant.load` so any subsequent store or syscall/CPI soundly invalidates the assumed value in LLVM MemorySSA/GVN while folding read-only deserialization and dispatch beforehand.

### 4.4 Cross-Call `ptr` Stack Unification
In `solana-sbpf 0.32.0` (flat contiguous stack for all versions), `verify_stack_for_peregrine()` checks `r10 == MM_STACK_START + stack_frame_size` and writable `regions[2]` (`len >= max_call_depth * stack_frame_size`) in O(1). `emit_function()` then computes `%host_r10 = getelementptr inbounds i8, ptr %s2_ha, i64 %hoff` directly from `ctx.regions[2].host_addr` (zero `inttoptr`, identical SSA base pointer as monomorphic bucket-2 accesses, `!invariant.load`) and derives virtual `r10` from a compile-time constant. When LLVM inlines a callee receiving `r1 = r10 - k`, stack bounds checks fold away and caller stack stores forward directly into the inlined callee in registers.

### 4.5 Hot-Only Lifting, Cold Delegation & Large-Spec Guard
- Lifts only `hot_fns` (`3%–20%` of typical DeFi binaries), keeping average Tier 2 compile time at **`~4.6–4.9 s`** while enabling full cross-function `-O3` inlining across the hot call graph.
- Unexecuted cold functions delegate via `ctx.tier1_fn_ptrs[func_idx]` (`call fastcc ... cold`), and unseen `CALL_REG` targets delegate to `ctx.tier1_call_reg_fn`.
- Specs with `> 160` hot functions automatically drop from `O3` to `O2` to cap `.text` footprint and compile latency.

---

## 5. Verification & Benchmark Results

### 5.1 Live Agave 5.0 Mainnet Validator A/B (`GuardKind::DirectMapped`)
Measured live on **Solana mainnet tip** via `agave-validator --experimental-parrot-jit` (`solana-sbpf 0.32.0`, branch `aviary/0.32`, AMD EPYC 9275F, LLVM 18.1.3, `AVIARY_AB_MODE=call`, `AVIARY_AB_TIERS=0,1,2`, `AVIARY_MAX_T1_PROGRAMS=64`, `AVIARY_COMPILE_THREADS=6`) over **13.7 minutes** (**10,930,176 invocations**, **211.9B CU** across **1,392 programs**, self-execution `this_call_ns` excluding nested CPIs):

- **Consensus & compiler pool**: **0 dead slots**, **0 bank hash mismatches**, **0 failed T2 compiles** (`132` T2 specs ready at `4.84 s` avg, `0` dropped telemetry batches).

| Live Mainnet Cohort | Parrot T0 (`ns/1kCU`) | Condor T1 (`ns/1kCU`) | **Peregrine T2 (`ns/1kCU`)** | **T2 vs T0** | **T2 vs T1** |
|---|---:|---:|---:|---:|---:|
| **Whole-chain** (1,392 progs, 70.7B CU/arm) | 2,758.7 | 1,592.1 | **1,506.6** | **1.83x** | **1.06x** |
| **Promoted T1+** (62 progs, 61.4B CU/arm) | 2,707.7 | 1,364.8 | **1,265.8** | **2.14x** | **1.08x** |
| **Peregrine T2+** (T2 progs, 36.4B CU/arm) | 2,564.6 | 1,335.6 | **1,158.3** | **2.21x** | **1.15x** |
| **Pure T2 Hits** (`74.4%` calls, `92.9%` CU, 33.8B CU) | 2,564.6 | 1,335.6 | **1,069.1** | **2.40x** | **1.25x** |

**Highlighted live mainnet programs & exact matched `(Program, Discriminator)` A/B wins**:
- `zod11Jzp72T6` (98.8B CU): Parrot `2,110.4` → Condor T1 `997.5` (`2.12x`) → **Peregrine T2 `866.7` (`2.43x` vs T0, `1.15x` vs T1)**
- `ATokenGPvb` (`disc=01`, 1.12B CU): Parrot `4,597.2` → Condor T1 `2,339.9` (`1.96x`) → **Peregrine T2 `1,987.4` (`2.31x` vs T0, `1.18x` vs T1)**
- `pAMMBay6oc` (`disc=33e685a4017f83ad`, Pump AMM `sell`): Parrot `3,693.0` → Condor T1 `1,698.3` (`2.17x`) → **Peregrine T2 `1,442.6` (`2.56x` vs T0, `1.18x` vs T1)**
- `pAMMBay6oc` (`disc=c2ab1c46684d5b2f`, Pump AMM `buy`): Parrot `4,235.9` → Condor T1 `1,797.8` (`2.36x`) → **Peregrine T2 `1,613.0` (`2.63x` vs T0, `1.11x` vs T1)**
- `KLend2g3cP87` (Kamino Lend): Parrot `2,605.8` → Condor T1 `1,145.3` (`2.28x`) → **Peregrine T2 `993.7` (`2.62x` vs T0, `1.15x` vs T1)**

*(Note: the run above preceded commit `7db080b`, which subsequently eliminated the 3× region-scan dispatch, global T2 hit mutex, and tiny-CU feedback overhead — and bumped `AVIARY_MAX_T1_PROGRAMS=200` with `AVIARY_AB_MODE=window` for zero I-cache cross-tier thrashing.)*

### 5.2 Offline 100-Slot 4-Way Benchmark (`seashell-replay`, `solana-sbpf 0.28.0`)
Single-core pinned (`CONDOR_PIN_CORE=12`) 3-round p50 replay of 100 consecutive mainnet slots (`470154817..=470154916`, **38,628 transactions**, **539 programs / 527 invoked**, **47,198 accounts**, `promote_cu = 10M`, `PEREGRINE_PROG_CU = 8M`, `PEREGRINE_CAND_CU = 3M`, `PEREGRINE_MAX_SPECS = 4`):

- **Fidelity vs. Parrot JIT (cold + full warm T2 pass)**: `0` outcome/error diffs, `0` CU diffs, `0` syscall diffs, `0` log diffs, exact 47,198-account state hash (`0xfe656fd392b00e77`), `28/28` T1 + `44` T2 specs across 20 programs (`0` failures, avg `4.64 s/spec`, `75.5%` of T1 CU).

| Scope | Legacy JIT | Parrot (T0) | Condor (T0+T1) | **Peregrine (T0+T1+T2)** | **T2 vs T0** | **T2 vs Legacy** | **T2 vs T1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Whole-chain instructions (527 progs)** | 2,590.0 ms | 3,031.8 ms | 1,497.9 ms | **1,276.6 ms** | **2.37x** | **2.03x** | **1.17x** |
| **Promoted 28 programs (instructions)** | 2,045.1 ms | 2,360.4 ms | 851.5 ms | **621.2 ms** | **3.80x** | **3.29x** | **1.37x** |
| **Peregrine 20 programs (instructions)** | 1,910.0 ms | 2,194.8 ms | 787.9 ms | **556.9 ms** | **3.94x** | **3.43x** | **1.41x** |
| **SBPF V0 instructions (174,416 runs)** | 2,293.1 ms | 2,715.4 ms | 1,291.0 ms | **1,074.1 ms** | **2.53x** | **2.13x** | **1.20x** |
| **SBPF V3 instructions (17,024 runs)** | 262.4 ms | 274.3 ms | 166.3 ms | **160.3 ms** | **1.71x** | **1.64x** | **1.04x** |
| **Total execution (insns + syscalls)** | 4,400.4 ms | 4,871.8 ms | 3,261.7 ms | **3,047.2 ms** | **1.60x** | **1.44x** | **1.07x** |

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
| `AVIARY=1` | off | Enable Condor T1 + Peregrine T2 + async background compiler pool |
| `AVIARY_T2_PROMOTE_CU` | `3000000` (prog `2×`) | Minimum Tier 1 CUs for a single discriminator to trigger PGO sampling |
| `AVIARY_T2_PROMOTE_CALLS` | `32` | Minimum calls before a discriminator is eligible for Tier 2 promotion |
| `AVIARY_T2_MAX_SPECS` | `4` | Maximum Tier 2 specializations compiled per program |
| `AVIARY_T2_SAMPLE_CALLS` | `8` | Interpreter PGO sample count per candidate discriminator |
| `PEREGRINE_MONO_MEM` | `1` | Set to `0` to disable PGO monomorphic bucket inline fast-paths |
| `PEREGRINE_OPT_LEVEL` | `O3` (`O2` if `>160` fns) | Override LLVM `opt` pipeline level for Tier 2 modules |
| `PEREGRINE_SHAPE_REPORT=1` | off | Print ABI::V1 discriminator and account-shape coverage stats |

---

## 7. What Remains for Production Hardening

- **Out-of-process `seccomp-bpf` compiler worker + W^X code arena**: Return plain relocatable `.o` bytes from a sandboxed worker, validate relocations against an explicit allowlist, and install into a strict `PROT_READ | PROT_EXEC` arena (replacing `dlopen`).
- **Direct-mapped `ix_data` constant folding**: Under `GuardKind::DirectMapped`, add sound `llvm.assume` propagation for the guarded discriminator bytes at `r2` (and immutable `ix_data_len` at `r2 - 8`) to unlock even stronger dead-handler pruning on Agave 5.0 direct-mapped programs.
- **Persistent specialization cache**: Cache compiled T1/T2 specs keyed by `(program_elf_hash, disc, guard_hash)` across validator restarts so hot mainnet programs boot straight into Tier 2.
