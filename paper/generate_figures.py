#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF figures (+ PNG previews) for arXiv Paper 2."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("~/projetos/ia/publish-release/paper2_eigen_cassandra_plss/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#334155"
PURPLE = "#6D28D9"


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    plt.close(fig)


# =============================================================================
# FIG 1: Eigen Exoskeleton (Beta) + Cassandra JEPA + PLSS Architecture
# =============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        n_tlines = title.count("\n") + 1
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top",
                fontsize=8.3, fontweight="bold", color=title_color, linespacing=1.16)
        body_y = y + h - (2.4 + 2.15 * n_tlines)
        ax.text(x + w / 2, body_y, body, ha="center", va="top",
                fontsize=7.0, color="#1E293B", linespacing=1.28)

    def arrow(x1, y1, x2, y2, color=SLATE, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=5,head_width=3",
                              connectionstyle=f"arc3,rad={rad}",
                              color=color, linewidth=1.45)
        ax.add_patch(arr)

    ax.text(54, 52.3, "Eigen Exoskeleton (Beta), Cassandra Zero-Softmax JEPA Critic & PLSS Pyramid",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0F172A")
    ax.text(54, 49.4, "0% Base Weight Mutation  |  Zero 128k Vocab Softmax  |  Fail-Closed bwrap + Worktree Rollback + KL=0 Cascade",
            ha="center", va="center", fontsize=8.2, color="#475569")

    # Left: LLM / Wire / AutoCalib
    box(1.0, 25.0, 23.0, 21.0, "Layer 1: cortex-wire\n& Anti-Spoof AutoCalib",
        "Multi-protocol proxy:\nAnthropic / OpenAI / LAN\nOpaqueStateEnvelope +\ncanonicalize_prefix\n\nbehavior_sha256 probe:\n100% spoof catch (4/4)\nAuto: L0 / L1 / L2_ssd",
        "#EFF6FF", BLUE, BLUE)

    box(1.0, 4.5, 23.0, 16.5, "Layer 0: Fail-Closed\nOracle & Sandbox",
        "bwrap --unshare-all +\nprlimit + seccomp-bpf\ngit worktree isolation\nAST weakened-test guard\ntree_fingerprint SHA-256",
        "#F1F5F9", SLATE, SLATE)

    # Middle Top: Cassandra + PLSS
    box(28.5, 25.0, 34.0, 21.0, "Cassandra JEPA Critic (31.6M)\n+ PLSS (Pyramid Long Story Short)",
        "0 vocab softmax params (hidden-state R=8)\nPLSS chronological salience compression:\n- Fixed sharp tail + bounded spans (<=8)\n- Midpoint RoPE + log(m) multiplicity bias\n- 20:1 to 37:1 (120-225 KiB; 6.97 MiB @256K)\n- Eliminates 512:1 cliff (-15.4 pts AUROC)\n- Calibrated (p_err, p_loop) in 1.6-5.6 ms",
        "#F5F3FF", PURPLE, PURPLE)

    # Middle Bottom: Mode C FORK-ON-TRIGGER
    box(28.5, 4.5, 34.0, 16.5, "Mode C Control: FORK-ON-TRIGGER\n(Neural Steering Falsified -> Backtrack)",
        "Modes A/B steering FALSIFIED (0% flips; -12.5pp)\nTrigger: high p_err / p_loop + H > 0.45 nats\nClean worktree backtrack (Mode C): +4.2pp LFM3\nLive Qwen4-35B fork: 0 FP harm, -14% tok/time",
        "#FEF2F2", RED, "#991B1B")

    # Right: Layer 3 Trace Cleaner + Cascade Distillation
    box(67.0, 25.0, 40.0, 21.0, "Layer 3: Trace Cleaner, 4-Bucket Splitter\n& Mini-Cascade GRPO (KL=0)",
        "trace_cleaner: strips scaffold, collapses dead-end\nloops (keeps error->fix), scrubs secrets/PII (0 leaks)\n4 buckets: clean | recovered | strip | quarantine\n\nStage 2A: Haiku low PRJ3 0/11->11/11 (-47% tok)\nStage 2B (LFM3 LoRA + Phase A Anti-Loop KL=0):\n0/66 -> 20/66 (SFT) -> 31/66, -51% tok, trunc 19->2",
        "#ECFDF5", TEAL, TEAL)

    box(67.0, 4.5, 40.0, 16.5, "Multi-Harness Compiler & Beta Control TUI",
        "Compiles 1 canonical recipe.yaml -> Claude Code,\nCodex, Antigravity (0-PreToolUse), OpenCode, bwrap\nRich/ANSI TUI (Beta): /compact, /rewind (worktree),\n/mode, /model (spoof badge), /clean-trace | 75/75 PASS",
        "#FFFBEB", AMBER, "#92400E")

    # Arrows
    arrow(24.5, 35.5, 28.0, 35.5, BLUE)
    arrow(12.5, 21.5, 12.5, 24.5, SLATE)
    arrow(45.5, 24.5, 45.5, 21.5, PURPLE)
    arrow(28.0, 12.8, 24.5, 12.8, RED)
    arrow(63.0, 35.5, 66.5, 35.5, TEAL)
    arrow(63.0, 12.8, 66.5, 12.8, AMBER)
    arrow(87.0, 24.5, 87.0, 21.5, TEAL)

    ax.text(54, 1.3, "Privacy boundary: Internal development logs used to train Cassandra are never redistributed; code, schema, vocab-free JEPA weights, and sanitized Claude 5.5 traces are open.",
            ha="center", va="center", fontsize=7.4, style="italic", color="#475569")

    save_fig(fig, "fig1_eigen_cassandra_plss")


# =============================================================================
# FIG 2: PLSS Compression Cliff (4K / 8K) & Cassandra v3-Long Scaling
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel A: PLSS Compression Cliff @ 4K & 8K (p_err & p_loop AUROC vs Compression Ratio)
    ratios_4k = [8.0, 19.7, 34.5, 64.0, 512.0]
    err_4k    = [0.8889, 0.8912, 0.8812, 0.8644, 0.8364]
    loop_4k   = [0.8506, 0.8516, 0.8384, 0.8199, 0.8076]

    ratios_8k = [8.0, 20.5, 36.8, 64.0, 512.0]
    err_8k    = [0.8592, 0.8569, 0.8556, 0.8491, 0.8106]
    loop_8k   = [0.8336, 0.8244, 0.8319, 0.8042, 0.7330]

    ax1.plot(ratios_4k, err_4k,  "-o", color=BLUE, linewidth=2.1, markersize=5.5, label="4K p_error AUROC")
    ax1.plot(ratios_4k, loop_4k, "--s", color=TEAL, linewidth=1.8, markersize=5.0, label="4K p_loop AUROC")
    ax1.plot(ratios_8k, err_8k,  "-^", color=PURPLE, linewidth=1.8, markersize=5.2, label="8K p_error AUROC")
    ax1.plot(ratios_8k, loop_8k, ":D", color=RED, linewidth=1.8, markersize=4.8, label="8K p_loop AUROC")

    ax1.axvspan(17, 41, color="#DCFCE7", alpha=0.50, label="PLSS Sweet Spot (20-37:1)")
    ax1.annotate("PLSS 20:1\n0.8912 (234x < KV)", xy=(19.7, 0.8912), xytext=(22, 0.912),
                 fontsize=7.3, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax1.annotate("512:1 Telephone-Game\nCliff (-10.1 pts loop)", xy=(512.0, 0.7330), xytext=(125, 0.725),
                 fontsize=7.3, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))

    ax1.set_xscale("log")
    ax1.set_xticks([8, 20, 36, 64, 512])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(6.5, 680)
    ax1.set_ylim(0.70, 0.94)
    ax1.set_xlabel("Token-to-Latent Compression Ratio (log scale)")
    ax1.set_ylabel("Held-Out Test AUROC")
    ax1.set_title("(a) PLSS Pyramid vs. Blind Compression Cliff (4K & 8K)")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white")

    # Panel B: Cassandra v3-Long Paired Cohort 10K+ & Mid-10K Clean-Tail Old-Error Memory
    labels_b = [
        "v2 @ last-512\n(Paired 10K+)",
        "v2 extrap @10K\n(Paired 10K+)",
        "TF-IDF @10K\n(Paired 10K+)",
        "v3-Long @512\n(Paired 10K+)",
        "v3-Long @10K\n(Paired 10K+)",
        "v3-Global @10K\n(Paired 10K+)",
        "Mid-10K Probe\n(last-512)",
        "Mid-10K Probe\n(v3 JEPA 10K)",
    ]
    vals_b = [0.6199, 0.6646, 0.7004, 0.7579, 0.8007, 0.8358, 0.8861, 0.9197]
    cols_b = ["#94A3B8", "#94A3B8", AMBER, BLUE, TEAL, TEAL, PURPLE, PURPLE]

    y = np.arange(len(labels_b))
    ax2.barh(y, vals_b, height=0.62, color=cols_b, alpha=0.92)
    for i, v in enumerate(vals_b):
        ax2.text(v + 0.008, y[i], f"{v:.4f}", va="center", fontsize=7.6,
                 fontweight="bold" if i in (4, 5, 7) else "normal", color=cols_b[i] if i >= 3 else SLATE)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_b, fontsize=7.7)
    ax2.invert_yaxis()
    ax2.set_xlim(0.50, 0.99)
    ax2.set_xlabel("Held-Out Test AUROC (Zero Session Overlap)")
    ax2.set_title("(b) Long-Horizon Scaling (10K Cache = 1.56 MiB, 78.6x < KV)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig2_plss_compression_cliff")


# =============================================================================
# FIG 3: The Agentic Overthinking Tax (Claude 5.5 12-Arm Matrix)
# =============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    efforts = ["low", "medium", "high", "max"]
    x = np.arange(len(efforts))
    haiku_pass  = [83.3, 100.0, 66.7, 33.3]
    sonnet_pass = [100.0, 100.0, 100.0, 50.0]
    opus_pass   = [83.3, 100.0, 83.3, 50.0]

    ax1.plot(x, sonnet_pass, "-o", color=TEAL, linewidth=2.3, markersize=6.5, label="Claude Sonnet 5.5")
    ax1.plot(x, opus_pass,   "--s", color=PURPLE, linewidth=2.0, markersize=5.8, label="Claude Opus 5.5")
    ax1.plot(x, haiku_pass,  ":^", color=BLUE, linewidth=2.0, markersize=6.0, label="Claude Haiku 5.5")
    ax1.axhline(66.7, color=AMBER, linestyle="-.", linewidth=1.3, label="Qwen4-35B Local LAN ($0)")

    ax1.annotate("Sonnet low: 6/6 (100%)\n1,926 think tok | $0.196",
                 xy=(0, 100.0), xytext=(0.25, 106.5),
                 fontsize=7.3, fontweight="bold", color=TEAL,
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))
    ax1.annotate("Overthinking Collapse:\nmax burns 208K-257K think tok\n-> 33%-50% PASS",
                 xy=(3, 50.0), xytext=(1.55, 36.0),
                 fontsize=7.3, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))

    ax1.set_xticks(x)
    ax1.set_xticklabels(efforts)
    ax1.set_ylim(22, 117)
    ax1.set_xlabel("Adaptive Thinking Effort Level")
    ax1.set_ylabel("Full Project Oracle PASS Rate (6 Projects, %)")
    ax1.set_title("(a) Inverted-U Overthinking Tax (Claude 5.5 Matrix)")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white")

    # Panel B: Cost ($) vs Accuracy Pareto Frontier (log x-axis)
    pts = [
        ("Haiku med\n($0.043, 100%)", 0.0431, 100.0, BLUE, "o", (8, -22)),
        ("Haiku low\n($0.029)", 0.0291, 83.3, BLUE, "o", (6, -6)),
        ("Haiku high", 0.0681, 66.7, BLUE, "s", (6, -6)),
        ("Haiku max\n($0.191)", 0.1913, 33.3, BLUE, "X", (7, -4)),
        ("Sonnet low\n($0.196, 100%, 104s)", 0.1962, 100.0, TEAL, "o", (8, -24)),
        ("Sonnet med", 0.2090, 100.0, TEAL, "o", (-62, 10)),
        ("Sonnet high", 0.3569, 100.0, TEAL, "s", (6, 8)),
        ("Sonnet max\n($4.10)", 4.0966, 50.0, TEAL, "X", (-46, -24)),
        ("Opus low", 0.5510, 83.3, PURPLE, "o", (6, -4)),
        ("Opus med\n($1.03)", 1.0331, 100.0, PURPLE, "o", (7, -4)),
        ("Opus high\n($1.87)", 1.8687, 83.3, PURPLE, "s", (7, -4)),
        ("Opus max\n($7.49, 2103s)", 7.4907, 50.0, RED, "X", (-62, 12)),
    ]
    for label, cost, acc, col, mk, (dx, dy) in pts:
        ax2.scatter([cost], [acc], s=70, color=col, marker=mk, zorder=5, edgecolors="white", linewidth=0.7)
        ax2.annotate(label, xy=(cost, acc), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.9, fontweight="bold" if ("100%" in label or "$7.49" in label) else "normal", color=col)

    ax2.set_xscale("log")
    ax2.set_xlim(0.02, 14.0)
    ax2.set_ylim(22, 114)
    ax2.set_xlabel("Total 6-Project API Cost (USD, log scale)")
    ax2.set_ylabel("Full Project Oracle PASS Rate (%)")
    ax2.set_title("(b) Cost vs. Accuracy Pareto Frontier (24x-174x Spread)")
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig3_overthinking_tax")


# =============================================================================
# FIG 4: Steering Falsification + Qwen4 Fork + LFM3 Mini-Cascade GRPO (KL=0)
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel A: Neural Steering Falsification vs Mode C Backtrack (LFM3 24 tasks)
    arms = [
        "Bare LFM3\n(Unsteered)",
        "Static GAPS\nSteering",
        "Mode A\nCass. GAPS",
        "Mode B\nGrad Nudge",
        "Mode D\nText Nudge",
        "Mode C\nBacktrack",
    ]
    pass_pct = [33.3, 20.8, 33.3, 33.3, 33.3, 37.5]
    cols_a = ["#94A3B8", RED, AMBER, AMBER, AMBER, TEAL]
    x1 = np.arange(len(arms))
    bars = ax1.bar(x1, pass_pct, width=0.58, color=cols_a, alpha=0.93)
    for i, v in enumerate(pass_pct):
        delta = v - 33.3
        tag = f"{v:.1f}%\n({delta:+.1f}pp)" if i > 0 else f"{v:.1f}%"
        ax1.text(x1[i], v + 0.9, tag, ha="center", va="bottom", fontsize=7.2,
                 fontweight="bold" if i in (1, 5) else "normal", color=cols_a[i] if i > 0 else SLATE)
    ax1.axhline(33.3, color=SLATE, linestyle=":", linewidth=1.1)
    ax1.text(0.03, 0.95,
             "Live Qwen4-35B FORK-ON-TRIGGER (CPU 1.64ms):\n"
             "5/12 triggered -> 0 FP harm, 4/5 saved -14.0% tok (-20.8K)\n"
             "and -14.2% wall time (-54.6s)",
             transform=ax1.transAxes, va="top", ha="left", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=TEAL, alpha=0.95))
    ax1.set_xticks(x1)
    ax1.set_xticklabels(arms, fontsize=7.5)
    ax1.set_ylim(0, 52)
    ax1.set_ylabel("Full Task PASS Rate (24 bwrap Tasks, %)")
    ax1.set_title("(a) Steering Falsification vs. Mode C Backtrack")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Stage 2B LFM3-1.7B Mini-Cascade (LoRA + Phase A Anti-Loop GRPO KL=0)
    stages = ["Bare\nLFM3", "SFT LoRA\nEp 8", "SFT LoRA\nEp 15", "Phase A\nAnti-Loop\n(KL=0)", "Phase B\nCode RLVR\n(KL=0)"]
    cases  = [0, 2, 20, 31, 26]
    tokens = [8766, 5755, 4858, 4269, 3833]
    truncs = [19, 1, 4, 2, 3]
    x2 = np.arange(len(stages))

    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    b_cols = ["#94A3B8", BLUE, BLUE, TEAL, PURPLE]
    ax2.bar(x2, cases, width=0.52, color=b_cols, alpha=0.90, label="Oracle Cases Passed (/66)")
    ax2_t.plot(x2, [t / 1000.0 for t in tokens], "-o", color=RED, linewidth=2.0, markersize=5.5, label="Mean Tokens (K)")

    for i, (c, tr) in enumerate(zip(cases, truncs)):
        ax2.text(x2[i], c + 1.0, f"{c}/66\n(tr:{tr})", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold" if i == 3 else "normal", color=b_cols[i] if i > 0 else SLATE)
    ax2.text(0.03, 0.96,
             "Train PRJ1..4: 0/42 -> 31/42 (73.8%, PRJ1+2+3 PASS)\n"
             "Held-out PRJ5..6: 0/24 algo (format: trunc 6->0, -38% tok)",
             transform=ax2.transAxes, va="top", ha="left", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor=AMBER, alpha=0.95))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=7.5)
    ax2.set_ylim(0, 48)
    ax2_t.set_ylim(0, 11.5)
    ax2.set_ylabel("Oracle Cases Passed (out of 66)", color=SLATE)
    ax2_t.set_ylabel("Mean Generated Tokens (K)", color=RED)
    ax2_t.tick_params(axis="y", colors=RED)
    ax2.set_title("(b) LFM3-1.7B Mini-Cascade LoRA + GRPO (KL=0)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_steering_fork_cascade")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 PDF+PNG figures in", OUT)
