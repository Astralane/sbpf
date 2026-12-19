#!/usr/bin/env python3
"""Generate publication-grade PNG visualizations for the Aviary Zen-5 Microarchitecture Study.

Reads zero-multiplexed AMD Zen 5 (EPYC 9275F) hardware PMU JSON datasets captured over
2,299 consecutive Solana mainnet slots (483123263 -> 483125562, 5.10M executions, 102.6B CU).
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.8,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})

C_T0 = "#64748b"   # Slate gray (Parrot-Opt baseline)
C_T1 = "#2563eb"   # Royal blue (Condor T1)
C_T2 = "#059669"   # Emerald green (Peregrine T2 all)
C_T2H = "#047857"  # Deep emerald (Peregrine Pure T2 Hits)
C_ACC = "#d97706"  # Amber accent
C_RED = "#dc2626"  # Red highlight

mem = json.load(open(os.path.join(DATA_DIR, "pmu_mem_latest.json")))
core = json.load(open(os.path.join(DATA_DIR, "pmu_core_latest.json")))

def per_kcu(bucket, idx):
    return bucket["c"][idx] / (bucket["cu"] / 1000.0) if bucket["cu"] > 0 else 0.0

def ipc(bucket):
    return bucket["c"][1] / bucket["c"][0] if bucket["c"][0] > 0 else 0.0

KNOWN_LABELS = {
    "zod11Jzp72T6": "zod11Jzp (DEX/Arb)",
    "pAMMBay6oceH": "PumpSwap AMM",
    "ATokenGPvbdG": "Assoc. Token (ATA)",
    "DiabLokxisGR": "DiabLokx (Compute)",
    "CAMMCzo5YL8w": "Raydium CLMM",
    "6EF8rrecthR5": "Pump.fun",
    "JUP6LkbZbjS1": "Jupiter v6",
    "MAyhSmzXzV1p": "MAyhSmzX (DeFi)",
    "TokenzQdBNbL": "SPL Token-2022",
    "EHbpdi8WraHg": "EHbpdi8W (sBPF v3)",
    "EtrnLzgbS7nM": "EtrnLzgb (DeFi)",
    "Prism8hsRo6W": "Prism8hs (Router)",
    "whirLbMiicVd": "Orca Whirlpool",
    "2ygRa2JZreUe": "2ygRa2JZ (DeFi)",
    "BiSoNHVpsVZW": "BiSoNHVp (DeFi)",
    "FLASHX8DrLbg": "FlashX (Router)",
    "MEViEnscUm6t": "MEViEnsc (MEV)",
    "6Vo3245eszAb": "6Vo3245e (DeFi)",
    "LBUZKhRxPF3X": "Meteora DLMM",
    "4Qv3mbzcq1bK": "4Qv3mbzc (Compute)",
    "pfeeUxB6jkeY": "Pump.fun Fee",
}

def short_label(pid):
    p12 = pid[:12]
    return KNOWN_LABELS.get(p12, p12)


# ============================================================================
# FIGURE 1: Executive Hero — Speedup Across Cohorts + 8-Counter Zen-5 PMU Profile
# ============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Cycles/kCU & Speedup vs Parrot-Opt on PEREGRINE T2+ and cohorts
    cohorts = [
        ("Whole-Chain\n(1,273 progs)", mem["whole"]),
        ("Promoted T1+\n(Warm progs)", mem["promoted_t1"]),
        ("Peregrine T2+\n(All T2 progs)", mem["promoted_t2"]),
    ]
    x = np.arange(len(cohorts) + 1)
    t0_vals = [per_kcu(c[1][0], 0) for c in cohorts] + [per_kcu(mem["promoted_t2"][0], 0)]
    t1_vals = [per_kcu(c[1][1], 0) for c in cohorts] + [np.nan]
    t2_vals = [per_kcu(c[1][2], 0) for c in cohorts] + [per_kcu(mem["promoted_t2_hits"], 0)]

    w = 0.25
    b0 = ax1.bar(x[:3] - w, t0_vals[:3], w, label="T0: Parrot-Opt (baseline)", color=C_T0, edgecolor="white", linewidth=0.8)
    b1 = ax1.bar(x[:3],     t1_vals[:3], w, label="T1: Condor (LLVM -O2)", color=C_T1, edgecolor="white", linewidth=0.8)
    b2 = ax1.bar(x[:3] + w, t2_vals[:3], w, label="T2: Peregrine (PGO LLVM -O3)", color=C_T2, edgecolor="white", linewidth=0.8)

    # Pure T2 Hits comparison bar at x=3
    ax1.bar([3 - w/2], [t0_vals[3]], w, color=C_T0, edgecolor="white", linewidth=0.8)
    b2h = ax1.bar([3 + w/2], [t2_vals[3]], w, label="T2: Peregrine Pure Hits (93.6% CU)", color=C_T2H, edgecolor="white", linewidth=0.8, hatch="///", alpha=0.95)

    for i in range(3):
        ax1.text(x[i] - w, t0_vals[i] + 180, f"{t0_vals[i]/1000:.2f}k", ha="center", va="bottom", fontsize=8.5, color="#334155")
        sp1 = t0_vals[i] / t1_vals[i]
        ax1.text(x[i], t1_vals[i] + 180, f"{t1_vals[i]/1000:.2f}k\n({sp1:.2f}×)", ha="center", va="bottom", fontsize=8.5, color=C_T1, fontweight="bold")
        sp2 = t0_vals[i] / t2_vals[i]
        ax1.text(x[i] + w, t2_vals[i] + 180, f"{t2_vals[i]/1000:.2f}k\n({sp2:.2f}×)", ha="center", va="bottom", fontsize=8.5, color=C_T2, fontweight="bold")

    sp_h = t0_vals[3] / t2_vals[3]
    ax1.text(3 - w/2, t0_vals[3] + 180, f"{t0_vals[3]/1000:.2f}k", ha="center", va="bottom", fontsize=8.5, color="#334155")
    ax1.text(3 + w/2, t2_vals[3] + 180, f"{t2_vals[3]/1000:.2f}k\n({sp_h:.2f}×)", ha="center", va="bottom", fontsize=9.2, color=C_T2H, fontweight="bold")

    # 2.00x target reference line relative to T2+ T0
    half_t0 = t0_vals[2] / 2.0
    ax1.axhline(half_t0, color=C_ACC, linestyle="--", linewidth=1.35, alpha=0.9, zorder=4)
    ax1.text(
        1.5, half_t0 - 650, f"2.00× target ({half_t0/1000:.2f}k cyc/kCU)",
        fontsize=8.5, color="#92400e", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor=C_ACC, lw=0.9, alpha=0.95),
        zorder=5,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cohorts] + ["Peregrine T2+\nPure Hits"], fontsize=9.5)
    ax1.set_ylabel("Hardware Cycles per 1,000 CU (lower is faster)")
    ax1.set_title("A. Solana Mainnet Execution Cost (2,299 Slots, 102.6B CU)")
    ax1.set_ylim(0, 11800)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel B: Normalized 8-Counter Zen-5 PMU Profile on PEREGRINE T2+ (T0 = 100%)
    t0_m, t1_m, t2h_m = mem["promoted_t2"][0], mem["promoted_t2"][1], mem["promoted_t2_hits"]
    t0_c, t1_c, t2h_c = core["promoted_t2"][0], core["promoted_t2"][1], core["promoted_t2_hits"]

    metrics = [
        ("Cycles / kCU",        per_kcu(t0_m, 0), per_kcu(t1_m, 0), per_kcu(t2h_m, 0)),
        ("Instructions / kCU",  per_kcu(t0_m, 1), per_kcu(t1_m, 1), per_kcu(t2h_m, 1)),
        ("Branches / kCU",      per_kcu(t0_c, 2), per_kcu(t1_c, 2), per_kcu(t2h_c, 2)),
        ("Branch Mispred/kCU",  per_kcu(t0_c, 3), per_kcu(t1_c, 3), per_kcu(t2h_c, 3)),
        ("L1I Misses / kCU",    per_kcu(t0_c, 4), per_kcu(t1_c, 4), per_kcu(t2h_c, 4)),
        ("L1D Misses / kCU",    per_kcu(t0_m, 2), per_kcu(t1_m, 2), per_kcu(t2h_m, 2)),
        ("iTLB Misses / kCU",   per_kcu(t0_m, 3), per_kcu(t1_m, 3), per_kcu(t2h_m, 3)),
        ("dTLB Misses / kCU",   per_kcu(t0_m, 4), per_kcu(t1_m, 4), per_kcu(t2h_m, 4)),
    ]

    y = np.arange(len(metrics))
    h = 0.34
    t1_pct = [100.0 * m[2] / m[1] for m in metrics]
    t2_pct = [100.0 * m[3] / m[1] for m in metrics]

    ax2.axvline(100.0, color=C_T0, linestyle="--", linewidth=1.3, label="T0: Parrot-Opt (100%)")
    ax2.barh(y - h/2, t1_pct, h, color=C_T1, label="T1: Condor (% of T0)", edgecolor="white", linewidth=0.7)
    ax2.barh(y + h/2, t2_pct, h, color=C_T2H, label="T2: Peregrine Pure Hits (% of T0)", edgecolor="white", linewidth=0.7)

    for i, m in enumerate(metrics):
        d2 = t2_pct[i] - 100.0
        ax2.text(t1_pct[i] + 1.5, y[i] - h/2, f"{t1_pct[i]:.1f}%", va="center", ha="left", fontsize=8.5, color=C_T1)
        ax2.text(t2_pct[i] + 1.5, y[i] + h/2, f"{t2_pct[i]:.1f}% ({d2:+.1f}%)", va="center", ha="left", fontsize=8.8, color=C_T2H, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([m[0] for m in metrics], fontsize=9.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative to Parrot-Opt T0 = 100% (lower is better)")
    ax2.set_title("B. All 8 Zen-5 Hardware PMU Counters (PEREGRINE T2+, 0% Mux)")
    ax2.set_xlim(0, 118)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    fig.suptitle("Aviary Multi-Tier sBPF Compiler on Real Solana Mainnet — AMD EPYC 9275F (Zen 5)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_tier_speedup_and_pmu_overview.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


# ============================================================================
# FIGURE 2: Top 18 Real Mainnet Programs — Condor T1 vs Peregrine T2 Pure Hits
# ============================================================================
def make_fig2():
    rows = []
    for p in mem["programs"][:25]:
        t0, t1, t2, th = p["t0"], p["t1"], p["t2"], p["t2_pure_hits"]
        if t0["cu"] < 20_000_000 or th["cu"] < 20_000_000:
            continue
        c0 = per_kcu(t0, 0)
        c1 = per_kcu(t1, 0)
        c2 = per_kcu(t2, 0)
        ch = per_kcu(th, 0)
        if c0 <= 0 or c1 <= 0 or ch <= 0:
            continue
        rows.append({
            "label": short_label(p["program_id"]),
            "pid": p["program_id"][:12],
            "sp1": c0 / c1,
            "sp2": c0 / c2,
            "sph": c0 / ch,
            "cu_m": t2["cu"] / 1e6,
            "hit_pct": 100.0 * th["cu"] / t2["cu"] if t2["cu"] else 0.0,
        })
    # Pick top 20 by T2 CU (includes 4Qv3mbzc 4.40x & Prism8hs 2.42x), sort by Pure T2 speedup
    rows = sorted(rows, key=lambda r: -r["cu_m"])[:20]
    rows = sorted(rows, key=lambda r: -r["sph"])

    fig, ax = plt.subplots(figsize=(13.5, 8.8))
    y = np.arange(len(rows))
    h = 0.36

    ax.axvline(1.0, color=C_T0, linestyle="-", linewidth=1.0, alpha=0.8)
    ax.axvline(2.0, color=C_ACC, linestyle="--", linewidth=1.4, label="2.00× Parrot-Opt Target")

    ax.barh(y - h/2, [r["sp1"] for r in rows], h, color=C_T1, alpha=0.88, label="T1: Condor (LLVM -O2)", edgecolor="white")
    ax.barh(y + h/2, [r["sph"] for r in rows], h, color=C_T2H, alpha=0.95, label="T2: Peregrine Pure Hits (PGO LLVM -O3)", edgecolor="white")

    for i, r in enumerate(rows):
        ax.text(r["sp1"] + 0.05, y[i] - h/2, f"{r['sp1']:.2f}×", va="center", ha="left", fontsize=8.5, color=C_T1)
        ax.text(r["sph"] + 0.05, y[i] + h/2, f"{r['sph']:.2f}×  ({r['cu_m']:.0f}M CU)", va="center", ha="left", fontsize=8.8, color=C_T2H, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlabel("Speedup over Parrot-Opt T0 (Cycles/kCU ratio — higher is faster)")
    ax.set_title("Per-Program Speedup Across Top 20 Solana Mainnet Programs (2,299 Slots, Zen 5 PMU)")
    ax.set_xlim(0, 5.25)
    ax.xaxis.grid(True, linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_top_mainnet_programs_speedup.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


# ============================================================================
# FIGURE 3: 2x2 Microarchitectural Deep-Dive (L1I, Branch Mispredicts, L1D, TLBs)
# ============================================================================
def make_fig3():
    # Match top 10 programs across both mem and core JSONs
    core_by_id = {p["program_id"]: p for p in core["programs"]}
    selected_prefixes = [
        "zod11Jzp72T6", "pAMMBay6oceH", "ATokenGPvbdG", "DiabLokxisGR",
        "CAMMCzo5YL8w", "6EF8rrecthR5", "TokenzQdBNbL", "whirLbMiicVd",
        "2ygRa2JZreUe", "4Qv3mbzcq1bK"
    ]
    mem_by_pref = {p["program_id"][:12]: p for p in mem["programs"]}
    core_by_pref = {p["program_id"][:12]: p for p in core["programs"]}
    progs = [p for p in selected_prefixes if p in mem_by_pref and p in core_by_pref]
    labels = [KNOWN_LABELS.get(p, p).replace(" (", "\n(") for p in progs]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2))
    x = np.arange(len(progs))
    w = 0.26

    # Panel A: L1I Misses / kCU
    ax = axes[0, 0]
    v0 = [per_kcu(core_by_pref[p]["t0"], 4) for p in progs]
    v1 = [per_kcu(core_by_pref[p]["t1"], 4) for p in progs]
    v2 = [per_kcu(core_by_pref[p]["t2"], 4) for p in progs]
    ax.bar(x - w, v0, w, color=C_T0, label="T0: Parrot-Opt")
    ax.bar(x,     v1, w, color=C_T1, label="T1: Condor")
    ax.bar(x + w, v2, w, color=C_T2H, label="T2: Peregrine")
    ax.set_title("A. L1 Instruction Cache Misses per 1,000 CU (−62.8% overall)")
    ax.set_ylabel("L1I Misses / kCU")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0, rotation=22, ha="right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55); ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=True)

    # Panel B: Branch Mispredicts / kCU
    ax = axes[0, 1]
    v0 = [per_kcu(core_by_pref[p]["t0"], 3) for p in progs]
    v1 = [per_kcu(core_by_pref[p]["t1"], 3) for p in progs]
    v2 = [per_kcu(core_by_pref[p]["t2"], 3) for p in progs]
    ax.bar(x - w, v0, w, color=C_T0, label="T0: Parrot-Opt")
    ax.bar(x,     v1, w, color=C_T1, label="T1: Condor")
    ax.bar(x + w, v2, w, color=C_T2H, label="T2: Peregrine")
    ax.set_title("B. Branch Mispredictions per 1,000 CU (−74.3% overall)")
    ax.set_ylabel("Branch Mispredicts / kCU")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0, rotation=22, ha="right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55); ax.set_axisbelow(True)

    # Panel C: L1D Misses / kCU
    ax = axes[1, 0]
    v0 = [per_kcu(mem_by_pref[p]["t0"], 2) for p in progs]
    v1 = [per_kcu(mem_by_pref[p]["t1"], 2) for p in progs]
    v2 = [per_kcu(mem_by_pref[p]["t2"], 2) for p in progs]
    ax.bar(x - w, v0, w, color=C_T0, label="T0: Parrot-Opt")
    ax.bar(x,     v1, w, color=C_T1, label="T1: Condor")
    ax.bar(x + w, v2, w, color=C_T2H, label="T2: Peregrine")
    ax.set_title("C. L1 Data Cache Misses per 1,000 CU (−30.8% overall)")
    ax.set_ylabel("L1D Misses / kCU")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0, rotation=22, ha="right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55); ax.set_axisbelow(True)

    # Panel D: Combined iTLB + dTLB Misses / kCU (stacked)
    ax = axes[1, 1]
    i0 = [per_kcu(mem_by_pref[p]["t0"], 3) for p in progs]
    d0 = [per_kcu(mem_by_pref[p]["t0"], 4) for p in progs]
    i1 = [per_kcu(mem_by_pref[p]["t1"], 3) for p in progs]
    d1 = [per_kcu(mem_by_pref[p]["t1"], 4) for p in progs]
    i2 = [per_kcu(mem_by_pref[p]["t2"], 3) for p in progs]
    d2 = [per_kcu(mem_by_pref[p]["t2"], 4) for p in progs]
    ax.bar(x - w, i0, w, color="#475569", label="T0 iTLB")
    ax.bar(x - w, d0, w, bottom=i0, color="#94a3b8", label="T0 dTLB")
    ax.bar(x,     i1, w, color="#1d4ed8", label="T1 iTLB")
    ax.bar(x,     d1, w, bottom=i1, color="#60a5fa", label="T1 dTLB")
    ax.bar(x + w, i2, w, color="#047857", label="T2 iTLB")
    ax.bar(x + w, d2, w, bottom=i2, color="#34d399", label="T2 dTLB")
    ax.set_title("D. iTLB + dTLB Misses per 1,000 CU (−69.3% iTLB, −65.7% dTLB)")
    ax.set_ylabel("TLB Misses / kCU (stacked iTLB + dTLB)")
    ax.set_ylim(0, 21.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0, rotation=22, ha="right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.55); ax.set_axisbelow(True)
    ax.legend(fontsize=7.8, ncol=3, frameon=True, loc="upper right")

    fig.suptitle("AMD Zen 5 Microarchitectural Breakdown Across Top Solana Mainnet Programs", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_memory_hierarchy_and_frontend.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


# ============================================================================
# FIGURE 4: Cycle Decomposition Trajectory in (Insns/kCU, IPC) Space
# ============================================================================
def make_fig4():
    fig, ax = plt.subplots(figsize=(12.2, 7.6))

    # Iso-cycle curves: cyc = insn / ipc => ipc = insn / cyc
    insn_grid = np.linspace(1500, 16500, 400)
    for cyc_lvl, lbl in [(3000, "3k cyc/kCU"), (4500, "4.5k"), (6000, "6k"), (9000, "9k"), (12000, "12k"), (18000, "18k")]:
        ipc_line = insn_grid / cyc_lvl
        ax.plot(insn_grid, ipc_line, linestyle=":", color="#cbd5e1", linewidth=1.1, zorder=1)
        # Label along right or top edge
        if 16000 / cyc_lvl <= 3.05:
            ax.text(16100, 16000 / cyc_lvl, lbl, fontsize=8.2, color="#64748b", va="center")
        else:
            x_pos = 3.02 * cyc_lvl
            if 1800 <= x_pos <= 16000:
                ax.text(x_pos, 3.04, lbl, fontsize=8.2, color="#64748b", ha="center")

    # Plot T0 -> T1 -> T2 trajectories for key programs + Aggregate PEREGRINE T2+
    traj_progs = [
        ("PEREGRINE T2+ (Aggregate)", mem["promoted_t2"][0], mem["promoted_t2"][1], mem["promoted_t2_hits"], True),
    ]
    mem_by_pref = {p["program_id"][:12]: p for p in mem["programs"]}
    for pref in ["zod11Jzp72T6", "pAMMBay6oceH", "CAMMCzo5YL8w", "TokenzQdBNbL", "6EF8rrecthR5", "DiabLokxisGR", "2ygRa2JZreUe", "4Qv3mbzcq1bK"]:
        if pref in mem_by_pref:
            p = mem_by_pref[pref]
            traj_progs.append((KNOWN_LABELS.get(pref, pref), p["t0"], p["t1"], p["t2_pure_hits"], False))

    for name, b0, b1, b2, is_agg in traj_progs:
        x0, y0 = per_kcu(b0, 1), ipc(b0)
        x1, y1 = per_kcu(b1, 1), ipc(b1)
        x2, y2 = per_kcu(b2, 1), ipc(b2)
        lw = 3.0 if is_agg else 1.4
        ms = 115 if is_agg else 52
        alpha = 1.0 if is_agg else 0.82
        z = 5 if is_agg else 3

        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=C_T1, lw=lw, alpha=alpha, shrinkA=5, shrinkB=5), zorder=z)
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=C_T2H, lw=lw, alpha=alpha, shrinkA=5, shrinkB=5), zorder=z)

        ax.scatter([x0], [y0], s=ms, color=C_T0, edgecolor="white", linewidth=1.1, zorder=z+1)
        ax.scatter([x1], [y1], s=ms, color=C_T1, edgecolor="white", linewidth=1.1, zorder=z+1)
        ax.scatter([x2], [y2], s=ms*1.15, color=C_T2H, marker="D", edgecolor="white", linewidth=1.1, zorder=z+2)

        # Clean non-overlapping label placement near T2 diamond
        dx, dy, ha = -180, 0.08, "right"
        if "zod11" in name:
            dx, dy, ha = 0, -0.14, "center"
        elif "Aggregate" in name:
            dx, dy, ha = 240, 0.16, "left"
        elif "PumpSwap" in name:
            dx, dy, ha = -200, 0.09, "right"
        elif "Pump.fun" in name:
            dx, dy, ha = 220, 0.09, "left"
        elif "Token-2022" in name:
            dx, dy, ha = 150, -0.14, "left"
        elif "CLMM" in name:
            dx, dy, ha = 160, 0.10, "left"
        elif "4Qv3" in name:
            dx, dy, ha = 120, 0.10, "left"
        elif "2ygR" in name:
            dx, dy, ha = 100, -0.13, "left"
        elif "Diab" in name:
            dx, dy, ha = 200, 0.08, "left"

        sp = per_kcu(b0, 0) / per_kcu(b2, 0)
        txt = f"{name}\n({sp:.2f}×)" if is_agg else f"{name} ({sp:.2f}×)"
        ax.text(x2 + dx, y2 + dy, txt, fontsize=9.8 if is_agg else 8.6,
                fontweight="bold" if is_agg else "normal",
                color="#0f172a" if is_agg else "#334155", ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor=C_T2H, lw=1.1) if is_agg else None,
                zorder=z+3)

    # Custom legend
    ax.scatter([], [], s=70, color=C_T0, label="T0: Parrot-Opt (start)")
    ax.scatter([], [], s=70, color=C_T1, label="T1: Condor (↑ IPC via LLVM regalloc & BTB)")
    ax.scatter([], [], s=80, color=C_T2H, marker="D", label="T2: Peregrine Pure Hits (↓ Insns via PGO & stack assume)")

    ax.set_xlim(1800, 16600)
    ax.set_ylim(0.45, 3.12)
    ax.set_xlabel("Retired x86-64 Instructions per 1,000 CU (left is fewer instructions)")
    ax.set_ylabel("Instructions Per Cycle — IPC (up is higher ILP)")
    ax.set_title("Cycle Decomposition: Condor T1 Lifts IPC (+40%), Peregrine T2 Cuts Instructions (−30.4%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
    ax.grid(False)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_ipc_vs_insn_decomposition.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


# ============================================================================
# FIGURE 5: Engineering Progression to 2.04x + Isolated Microbenchmarks
# ============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Step-by-step Mainnet Optimization Campaign (PEREGRINE T2+)
    stages = [
        "T0 Baseline\nParrot-Opt",
        "T1 Condor\n(Baseline)",
        "T2 Peregrine\n(Pre-L1D Opt)",
        "T2 + L1D CL\n& Pure-Leaf",
        "T2 + Stack Assume\n& Small-Helper\n(All T2 Arm)",
        "T2 Pure Hits\n(93.6% CU)",
    ]
    cycs = [9524.2, 6140.3, 5290.0, 5078.7, 4771.9, 4504.0]
    l1ds = [252.7,  207.2,  218.5,  189.0,  181.6,  172.1]
    spds = [1.00,   1.55,   1.80,   1.88,   1.93,   2.04]
    colors = [C_T0, C_T1, "#34d399", "#10b981", C_T2, C_T2H]

    x = np.arange(len(stages))
    bars = ax1.bar(x, cycs, width=0.58, color=colors, edgecolor="white", linewidth=1.0)
    for i, (c, s) in enumerate(zip(cycs, spds)):
        lbl = f"{c/1000:.2f}k\n({s:.2f}×)"
        ax1.text(x[i], c + 170, lbl, ha="center", va="bottom", fontsize=8.8,
                 fontweight="bold" if i >= 4 else "normal", color="#0f172a")

    ax1.axhline(9192.5 / 2.0, color=C_ACC, linestyle="--", linewidth=1.35, zorder=3)
    ax1.text(
        1.5, 9192.5 / 2.0 - 650, "2.00× target (4.60k cyc/kCU)",
        fontsize=8.3, color="#92400e", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor=C_ACC, lw=0.9, alpha=0.95),
        zorder=5,
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(x, l1ds, color="#dc2626", marker="o", linewidth=2.0, markersize=6.5, label="L1D Misses / kCU", zorder=6)
    ax1_r.set_ylabel("L1D Misses per 1,000 CU", color="#dc2626", fontweight="bold")
    ax1_r.tick_params(axis="y", colors="#dc2626")
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color("#dc2626")
    ax1_r.set_ylim(10, 275)
    ax1_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#fecaca", fontsize=8.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.5)
    ax1.set_ylabel("Hardware Cycles per 1,000 CU")
    ax1.set_ylim(0, 11200)
    ax1.set_title("A. Mainnet Optimization Progression (Cycles & L1D Misses)")
    ax1.yaxis.grid(True, linestyle="--", alpha=0.55)
    ax1.set_axisbelow(True)

    # Panel B: Isolated Microbenchmarks (aviary_vs_parrot_opt final build)
    wk = [
        "Falcon-512\n(170k CU\nCrypto NTT)",
        "Token-2022\nSingle-Region\n(1,475 CU)",
        "Token-2022\n30 Accts Warm\n(Direct-Mapped)",
        "Token-2022\n30 Accts Cold\n(Cache Misses)",
    ]
    t0_ns = [28352.1, 839.1, 881.8, 943.6]
    t1_ns = [26684.8, 522.6, 586.4, 618.8]
    t2_ns = [11417.3, 248.7, 255.9, 374.3]
    sp1 = [a/b for a, b in zip(t0_ns, t1_ns)]
    sp2 = [a/b for a, b in zip(t0_ns, t2_ns)]

    xm = np.arange(len(wk))
    wm = 0.28
    ax2.axhline(1.0, color=C_T0, linestyle="-", linewidth=1.0)
    ax2.axhline(2.0, color=C_ACC, linestyle="--", linewidth=1.3, label="2.00× Parrot-Opt")
    ax2.bar(xm - wm/2, sp1, wm, color=C_T1, label="T1: Condor vs Parrot-Opt", edgecolor="white")
    ax2.bar(xm + wm/2, sp2, wm, color=C_T2H, label="T2: Peregrine vs Parrot-Opt", edgecolor="white")

    for i in range(len(wk)):
        ax2.text(xm[i] - wm/2, sp1[i] + 0.08, f"{sp1[i]:.2f}×", ha="center", va="bottom", fontsize=8.8, color=C_T1, fontweight="bold")
        ax2.text(xm[i] + wm/2, sp2[i] + 0.08, f"{sp2[i]:.2f}×\n({t2_ns[i]:.0f} ns)", ha="center", va="bottom", fontsize=8.5, color=C_T2H, fontweight="bold")

    # Speed-of-light native Rust Zen 5 (-O3 -C target-cpu=native) callout banner (zero overlap)
    ax2.text(
        1.5, 4.30,
        "Native Rust Zen 5 (-O3 -C target-cpu=native) Speed-of-Light Ceiling:\n"
        "Falcon-512: 6,438 ns (4.40×) → Peregrine T2 = 1.77× native (77% gap closed)\n"
        "Token-2022: 59.6 ns entrypoint (17.4 ns proc-only) → T2 = 4.17×–4.29× native (76% gap closed)",
        ha="center", va="center", fontsize=7.6, color="#7c2d12", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fff7ed", edgecolor="#f97316", lw=0.95),
    )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(wk, fontsize=8.8)
    ax2.set_ylabel("Speedup over Parrot-Opt T0 (higher is faster)")
    ax2.set_ylim(0, 5.35)
    ax2.set_title("B. Isolated Microbenchmarks vs Native Rust Zen 5 Ceiling")
    ax2.yaxis.grid(True, linestyle="--", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    fig.suptitle("Optimization Campaign Trajectory & Single-Program Microbenchmarks", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_optimization_progression_and_microbench.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def _load_five_way_matched():
    """Load all 5 backends across the 58 matched hot mainnet programs (96.4% steady-state CU).

    - Parrot OG:    study/data/report_parrot_og.json (live mainnet T0 prior to Parrot-Opt)
    - Legacy JIT:   study/data/report_legacy_jit.json (3,017 live slots, upstream Agave x86-64 JIT;
                    shared Condor T1 anchor agrees to 1.8% with live steady-state)
    - Parrot-Opt / Condor T1 / Peregrine T2: pure steady-state zero-warmup delta
                    (study/data/report_warm_end.json - report_warm_start.json, 315s -> 585s)
    """
    d_og = json.load(open(os.path.join(DATA_DIR, "report_parrot_og.json")))
    d_leg = json.load(open(os.path.join(DATA_DIR, "report_legacy_jit.json")))
    d_ws = json.load(open(os.path.join(DATA_DIR, "report_warm_start.json")))
    d_we = json.load(open(os.path.join(DATA_DIR, "report_warm_end.json")))

    def _rate(arm):
        return 1000.0 * arm["self_ns"] / arm["cu"]

    p_og = {p["program_id"]: p for p in d_og["programs"] if p["t0"]["cu"] > 0}
    p_leg = {p["program_id"]: p for p in d_leg["programs"] if p["t0"]["cu"] > 0}
    p_ws = {p["program_id"]: p for p in d_ws["programs"]}
    p_we = {p["program_id"]: p for p in d_we["programs"]}

    p_delta = {}
    for k, pe in p_we.items():
        ps = p_ws.get(k)
        arms = {}
        ok = True
        for arm in ("t0", "t1", "t2"):
            cu = pe[arm]["cu"] - (ps[arm]["cu"] if ps else 0)
            ns = pe[arm]["self_ns"] - (ps[arm]["self_ns"] if ps else 0)
            if cu <= 0 or ns <= 0:
                ok = False
            arms[arm] = {"cu": cu, "self_ns": ns}
        if ok:
            p_delta[k] = arms

    common = sorted(set(p_og) & set(p_leg) & set(p_delta))
    weights = np.array(
        [p_delta[k]["t0"]["cu"] + p_delta[k]["t1"]["cu"] + p_delta[k]["t2"]["cu"] for k in common],
        dtype=float,
    )
    series = [
        ("Parrot OG",    "#dc2626", "--",  np.array([_rate(p_og[k]["t0"])    for k in common])),
        ("Legacy JIT",   "#d97706", "-.",  np.array([_rate(p_leg[k]["t0"])   for k in common])),
        ("Parrot-Opt",   "#475569", "-",   np.array([_rate(p_delta[k]["t0"]) for k in common])),
        ("Condor T1",    "#2563eb", "-",   np.array([_rate(p_delta[k]["t1"]) for k in common])),
        ("Peregrine T2", "#059669", "-",   np.array([_rate(p_delta[k]["t2"]) for k in common])),
    ]
    return common, weights, series


def _wquant(vals, weights, q):
    idx = np.argsort(vals)
    v, w = vals[idx], weights[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def make_fig6():
    """Fig 6: 5-Way Mainnet ECDF Overview (Parrot OG, Legacy JIT, Parrot-Opt, Condor T1, Peregrine T2)."""
    common, weights, series = _load_five_way_matched()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    # Panel A: CU-Weighted ECDF
    for name, color, ls, vals in series:
        idx = np.argsort(vals)
        v_sorted = vals[idx]
        w_cdf = np.cumsum(weights[idx]) / np.sum(weights)
        p50 = _wquant(vals, weights, 0.50)
        lw = 2.6 if name in ("Peregrine T2", "Condor T1") else 2.1
        ax1.step(
            np.concatenate([[0.0], v_sorted]),
            np.concatenate([[0.0], w_cdf]) * 100.0,
            where="post",
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{name}  (p50: {p50:,.0f})",
        )

    for q, lbl, dy in [(50, "p50", 1.8), (90, "p90", -4.2)]:
        ax1.axhline(q, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
        ax1.text(4680, q + dy, lbl, fontsize=8.3, color="#64748b", ha="right")

    ax1.set_xlim(0, 4800)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Execution Cost (ns / 1,000 CU, lower is faster)")
    ax1.set_ylabel("Cumulative Mainnet CU (%)")
    ax1.set_title("A. CU-Weighted Mainnet ECDF (58 Programs, 96.4% CU)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.7)

    # Panel B: Unweighted Program ECDF
    n = len(common)
    y_unw = np.arange(1, n + 1) / float(n) * 100.0
    for name, color, ls, vals in series:
        v_sorted = np.sort(vals)
        p50 = float(np.median(vals))
        lw = 2.6 if name in ("Peregrine T2", "Condor T1") else 2.1
        ax2.step(
            np.concatenate([[0.0], v_sorted]),
            np.concatenate([[0.0], y_unw]),
            where="post",
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{name}  (p50: {p50:,.0f})",
        )

    for q, lbl in [(50, "p50"), (90, "p90")]:
        ax2.axhline(q, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
        ax2.text(6350, q + 1.8, lbl, fontsize=8.3, color="#64748b", ha="right")

    ax2.set_xlim(0, 6500)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Execution Cost (ns / 1,000 CU, lower is faster)")
    ax2.set_ylabel("Cumulative Programs (%)")
    ax2.set_title("B. Unweighted Program ECDF (All 58 Matched Programs)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.7)

    # Panel C: CU-Weighted Mean Execution Cost + Pure T2 Hits
    labels = [s[0] for s in series] + ["Peregrine\nPure T2 Hits"]
    colors = [s[1] for s in series] + [C_T2H]
    means = [float(np.sum(s[3] * weights) / np.sum(weights)) for s in series]
    # Add Pure T2 Hits from steady_wallclock_delta.txt (812.4 ns/kCU, 98.1% T2 CU)
    means.append(812.4)
    og_ref = means[0]
    leg_ref = means[1]

    y = np.arange(len(labels))
    bars = ax3.barh(y, means, height=0.60, color=colors, edgecolor="white", linewidth=1.0)
    ax3.invert_yaxis()
    for i, m in enumerate(means):
        if i == 0:
            txt = f"{m:,.0f} ns/kCU  (1.00× OG)"
        elif i == 1:
            txt = f"{m:,.0f} ns/kCU  ({og_ref/m:.2f}× OG | 1.00× Leg)"
        elif i == 5:
            txt = f"{m:,.0f} ns/kCU  ({og_ref/m:.2f}× OG | {leg_ref/m:.2f}× Leg)"
        else:
            txt = f"{m:,.0f} ns/kCU  ({og_ref/m:.2f}× OG | {leg_ref/m:.2f}× Leg)"
        ax3.text(m + 45, y[i], txt, va="center", ha="left", fontsize=8.3,
                 fontweight="bold" if i >= 3 else "normal", color="#0f172a")

    ax3.set_yticks(y)
    ax3.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax3.set_xlim(0, 4550)
    ax3.set_xlabel("CU-Weighted Mean (ns / 1,000 CU)")
    ax3.set_title("C. 5-Backend Mainnet Cost & Speedup")
    ax3.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax3.set_axisbelow(True)

    fig.suptitle(
        "Solana Mainnet 5-Way Compiler Progression: Parrot OG → Legacy JIT → Parrot-Opt → Condor T1 → Peregrine T2",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig6_five_way_ecdf_overview.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def make_fig7():
    """Fig 7: 5-Way Timing KDE Density & Live Steady-State vs Saturated Replay Regime Comparison."""
    from scipy.stats import gaussian_kde

    common, weights, series = _load_five_way_matched()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Gaussian KDE across all 5 backends (58 matched programs)
    xs = np.linspace(0, 6200, 600)
    for name, color, ls, vals in series:
        clipped = vals[vals <= 7000]
        kde = gaussian_kde(clipped, bw_method=0.32)
        ys = kde(xs) * 1000.0  # density per 1k ns/kCU for clean y-axis numbers
        p50 = float(np.median(vals))
        lw = 2.4 if name in ("Peregrine T2", "Condor T1") else 1.9
        ax1.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, label=f"{name} (median {p50:,.0f} ns/kCU)")
        alpha = 0.14 if name in ("Peregrine T2", "Condor T1") else 0.06
        ax1.fill_between(xs, ys, color=color, alpha=alpha)
        ax1.axvline(p50, color=color, linestyle=":", linewidth=1.2, alpha=0.85)

    ax1.set_xlim(0, 6000)
    ax1.set_ylim(0, None)
    ax1.set_xlabel("Program Execution Cost (ns / 1,000 CU, lower is faster)")
    ax1.set_ylabel("Program Density (×10⁻³ per ns/kCU)")
    ax1.set_title("A. Program-Level Timing Density Across All 5 Backends")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

    # Panel B: Live Mainnet Steady-State vs 2,299-Slot Saturated Replay Speedups (vs Parrot-Opt T0)
    cohorts = ["Whole-Chain\n(All Progs)", "Promoted T1+\n(Warm Progs)", "Peregrine T2+\n(All T2 Arm)", "Peregrine\nPure T2 Hits"]
    # Pure steady-state wall-clock delta (315s -> 585s, zero warmup)
    live_wc = [1.60, 1.68, 1.73, 1.82]
    # Live steady-state 0%-mux PMU (mean of mem + core runs)
    live_pmu = [1.61, 1.67, 1.69, 1.74]
    # 2,299-slot saturated mainnet replay 0%-mux PMU (mem run)
    sat_pmu = [1.74, 1.84, 1.93, 2.04]

    x = np.arange(len(cohorts))
    w = 0.25
    b1 = ax2.bar(x - w, live_wc, w, color="#0ea5e9", label="Live Mainnet Steady-State (Wall-Clock Δ)", edgecolor="white")
    b2 = ax2.bar(x,     live_pmu, w, color=C_T2,     label="Live Mainnet Steady-State (PMU 0%-Mux)", edgecolor="white")
    b3 = ax2.bar(x + w, sat_pmu, w, color=C_T2H,     label="2,299-Slot Saturated Replay (PMU 0%-Mux)", edgecolor="white")

    for bars, col in [(b1, "#0369a1"), (b2, "#047857"), (b3, "#064e3b")]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.03, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax2.axhline(1.0, color=C_T0, linewidth=1.0)
    ax2.axhline(2.0, color=C_ACC, linestyle="--", linewidth=1.3, label="2.00× Parrot-Opt")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cohorts, fontsize=9.2)
    ax2.set_ylabel("Peregrine T2 Speedup over Parrot-Opt T0")
    ax2.set_ylim(0.85, 2.32)
    ax2.set_title("B. Live Mainnet Steady-State vs Saturated Replay Regimes")
    ax2.yaxis.grid(True, linestyle="--", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4)

    fig.suptitle("5-Backend Timing Distribution & Mainnet Operating Regimes (Zen 5 EPYC 9275F)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig7_five_way_timing_and_steady_state.png")
    plt.savefig(out)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All 7 figures generated successfully.")
