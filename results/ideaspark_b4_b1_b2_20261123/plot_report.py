"""Generate figures for the 2026-11-23 IdeaSpark B4 / B1 / B2 synthesis report.

Reads only CSV files in the same directory:
  - benchmark_9_tools_b5.csv
  - training_51steps.csv
  - b1_4b_audit_summary.csv
  - b2_controlled_readout_summary.csv

Writes:
  - fig_eval_and_diagnostics.{png,pdf}
  - fig_training_b4v5.{png,pdf}

Usage: python3 plot_report.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_eval_and_diagnostics():
    bench = [r for r in csv.DictReader(open(HERE / "benchmark_9_tools_b5.csv")) if r["key"] != "all"]
    overall = next(r for r in csv.DictReader(open(HERE / "benchmark_9_tools_b5.csv")) if r["key"] == "all")
    b1 = [r for r in csv.DictReader(open(HERE / "b1_4b_audit_summary.csv"))
          if r["setting"] == "calibrated_answer_slot" and r["stratum"] != "All_90"]
    b2 = list(csv.DictReader(open(HERE / "b2_controlled_readout_summary.csv")))

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained", dpi=180)

    # Panel A: Paired accuracy delta (GRPO+B4 v5 minus SFT->GRPO, Tools B5)
    ax = axes[0, 0]
    names = [f"{r['benchmark']} (n={r['n']})" for r in bench] + [f"Overall Micro (n={overall['n']})"]
    deltas = [float(r["delta_b4_vs_grpo_pp"]) for r in bench] + [float(overall["delta_b4_vs_grpo_pp"])]
    colors = ["#2ca02c" if d > 0 else ("#d62728" if d < -3 else "#ff7f0e") for d in deltas]
    y_pos = list(range(len(names)))
    ax.barh(y_pos, deltas, color=colors, alpha=0.85, edgecolor="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.9, ls="--")
    for y, d in zip(y_pos, deltas):
        offset = 0.25 if d >= 0 else -0.25
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, y, f"{d:+.2f} pp", va="center", ha=ha, fontsize=8, fontweight="bold")
    ax.set_yticks(y_pos, names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-16.5, 4.5)
    ax.set_xlabel("Strict accuracy delta: GRPO + B4 v5 minus standard SFT -> GRPO (pp)")
    ax.set_title("(A) 9-Benchmark Tools B5 Paired Delta (Step 51, frozen vision tower)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25, axis="x")

    # Panel B: Crop-scale & secondary sub-zoom shift on VisualProbe-Hard vs Overall
    ax = axes[0, 1]
    vp = next(r for r in bench if r["key"] == "visualprobe_hard")
    metrics = [
        ("VP-Hard\nobs_k sub-crop (%)", float(vp["grpo_obsk_traj_pct"]), float(vp["b4v5_obsk_traj_pct"])),
        ("VP-Hard\nmin area <0.25% (%)", float(vp["grpo_min_lt_025_pct"]), float(vp["b4v5_min_lt_025_pct"])),
        ("VP-Hard\npeak zoom x10 (%)", float(vp["grpo_med_max_zoom"]) * 10, float(vp["b4v5_med_max_zoom"]) * 10),
        ("All 8,296\nobs_k sub-crop (%)", float(overall["grpo_obsk_traj_pct"]), float(overall["b4v5_obsk_traj_pct"])),
        ("All 8,296\nmin area <0.25% (%)", float(overall["grpo_min_lt_025_pct"]), float(overall["b4v5_min_lt_025_pct"])),
    ]
    x = list(range(len(metrics)))
    w = 0.36
    v_grpo = [m[1] for m in metrics]
    v_b4 = [m[2] for m in metrics]
    b_g = ax.bar([i - w / 2 for i in x], v_grpo, width=w, label="Standard SFT -> GRPO", color="tab:blue", edgecolor="k", lw=0.5)
    b_v = ax.bar([i + w / 2 for i in x], v_b4, width=w, label="GRPO + B4 v5", color="tab:red", edgecolor="k", lw=0.5)
    for idx, (rect1, rect2) in enumerate(zip(b_g, b_v)):
        lbl1 = f"{v_grpo[idx]/10:.2f}x" if idx == 2 else f"{v_grpo[idx]:.1f}%"
        lbl2 = f"{v_b4[idx]/10:.2f}x" if idx == 2 else f"{v_b4[idx]:.1f}%"
        ax.text(rect1.get_x() + rect1.get_width() / 2, rect1.get_height() + 1.0, lbl1, ha="center", fontsize=7.5)
        ax.text(rect2.get_x() + rect2.get_width() / 2, rect2.get_height() + 1.0, lbl2, ha="center", fontsize=7.5)
    ax.set_xticks(x, [m[0] for m in metrics], fontsize=8)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Percentage (%) [or zoom x10 on bar 3]")
    ax.set_title("(B) Coarse-Grid + Step-Delta Suppression of Tight Sub-Zooming", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    # Panel C: B1 90-card slot-calibrated frozen-4B audit by stratum
    ax = axes[1, 0]
    strata = [f"{r['stratum']} (n={r['scored']})" for r in b1]
    xs = list(range(len(strata)))
    w3 = 0.25
    r_pass = [int(r["passed"]) / int(r["scored"]) * 100 for r in b1]
    r_orig = [int(r["orig_high_gt_060"]) / int(r["scored"]) * 100 for r in b1]
    r_ref = [int(r["ref_low_lt_080"]) / int(r["scored"]) * 100 for r in b1]
    ax.bar([i - w3 for i in xs], r_pass, width=w3, label="Passed all gates (7/90 = 7.8%)", color="#2ca02c", edgecolor="k", lw=0.5)
    ax.bar(xs, r_orig, width=w3, label="Original image already >0.60 (65/90)", color="#ff7f0e", edgecolor="k", lw=0.5)
    ax.bar([i + w3 for i in xs], r_ref, width=w3, label="With ref crop still <0.80 (27/90)", color="#9467bd", edgecolor="k", lw=0.5)
    for i in xs:
        ax.text(i - w3, r_pass[i] + 1.2, f"{int(b1[i]['passed'])}/{b1[i]['scored']}", ha="center", fontsize=7.5)
        ax.text(i, r_orig[i] + 1.2, f"{int(b1[i]['orig_high_gt_060'])}/{b1[i]['scored']}", ha="center", fontsize=7.5)
        ax.text(i + w3, r_ref[i] + 1.2, f"{int(b1[i]['ref_low_lt_080'])}/{b1[i]['scored']}", ha="center", fontsize=7.5)
    ax.set_xticks(xs, strata, fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Share of scored B1 candidates (%)")
    ax.set_title("(C) B1 Frozen-4B Information-Gap Audit (Slot-Calibrated, N=90)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25, axis="y")

    # Panel D: B2 controlled readout vs Whole-Stack gold likelihood T
    ax = axes[1, 1]
    b2_panels = [
        ("VP-Hard All Flips\n(28 pairs)", b2[0]),
        ("VP-Hard Visually\nDirected (7 pairs)", b2[1]),
        ("Natural Cross-Y\n(32 pairs, 8 fam)", b2[2]),
        ("Natural Same-Y\nDirected (4 pairs)", b2[4]),
    ]
    xp = list(range(len(b2_panels)))
    r_T = [int(p[1]["whole_stack_T_win"]) / int(p[1]["total"]) * 100 for p in b2_panels]
    r_L = [int(p[1]["lowres_select_win"]) / int(p[1]["total"]) * 100 for p in b2_panels]
    r_B2 = [int(p[1]["signed_B2_win"]) / int(p[1]["total"]) * 100 for p in b2_panels]
    ax.bar([i - w3 for i in xp], r_T, width=w3, label="Whole-stack T = l(H) - l(O)", color="tab:blue", edgecolor="k", lw=0.5)
    ax.bar(xp, r_L, width=w3, label="Selection L - O (low-res stack)", color="tab:cyan", edgecolor="k", lw=0.5)
    ax.bar([i + w3 for i in xp], r_B2, width=w3, label="Hi-res detail B2 = l(H) - l(L)", color="tab:orange", edgecolor="k", lw=0.5)
    for i, (_, row) in enumerate(b2_panels):
        tot = int(row["total"])
        ax.text(i - w3, r_T[i] + 1.5, f"{row['whole_stack_T_win']}/{tot}", ha="center", fontsize=7.5)
        ax.text(i, r_L[i] + 1.5, f"{row['lowres_select_win']}/{tot}", ha="center", fontsize=7.5)
        ax.text(i + w3, r_B2[i] + 1.5, f"{row['signed_B2_win']}/{tot}", ha="center", fontsize=7.5)
    ax.axhline(50, color="gray", lw=0.8, ls=":")
    ax.set_xticks(xp, [p[0] for p in b2_panels], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Agreement with target direction (%)")
    ax.set_title("(D) Controlled Readout: Whole-Stack T vs Low-Res Selection vs B2", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(
        "IdeaSpark Signal Diagnostics (2026-11-23): Coarse-grid step shaping helps medium panels (+1.2~1.6 pp) "
        "but suppresses tight sub-zooming on VP-Hard (-13.21 pp);\n"
        "B1 offline probes saturate on 2M originals (65/90), while whole-stack readout T preserves region-selection value (22/28)",
        fontsize=10.5,
    )
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"fig_eval_and_diagnostics.{ext}")
    plt.close(fig)


def make_training_curves():
    rows = list(csv.DictReader(open(HERE / "training_51steps.csv")))
    arms = {
        "SFT_GRPO": ("Standard SFT -> GRPO (vitfrozen)", "tab:blue"),
        "GRPO_B4_v5": ("SFT -> GRPO + B4 v5 (step-marginal)", "tab:red"),
    }
    panels = [
        ("reward", "Rollout strict accuracy (0/1 reward)", "accuracy"),
        ("mean_crops", "Mean executed crops / trajectory (cap 5)", "crops"),
        ("cap5_share", "Share of trajectories using all 5 crops", "share"),
        ("gen_tokens", "Mean generated tokens / trajectory", "tokens"),
        ("proc_tokens", "Mean processed tokens / trajectory (incl. vision)", "tokens"),
        ("adv_nonzero_share", "Nonzero-advantage response token share", "share"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), layout="constrained", dpi=180)
    for ax, (key, title, ylabel) in zip(axes.flat, panels):
        for arm_id, (label, color) in arms.items():
            sub = [r for r in rows if r["arm"] == arm_id and r[key] != ""]
            xs = [int(r["step"]) for r in sub]
            ys = [float(r[key]) for r in sub]
            ax.plot(xs, ys, label=label, color=color, lw=1.8, alpha=0.9)
            if ys:
                dy = 5 if arm_id == "GRPO_B4_v5" else -7
                ax.annotate(f"{ys[-1]:.3g}", (xs[-1], ys[-1]), color=color, fontsize=7.5,
                            xytext=(3, dy), textcoords="offset points")
        ax.margins(x=0.08)
        for seam in (8, 16):
            ax.axvline(seam, color="tab:red", lw=0.6, ls=":", alpha=0.45)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Runner step (1 pass over 13,000-item pool = 51 steps)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)

    # Inset / annotation on panel 6 noting B4 zero-gain turn share = 37.21%
    b4_zg = [float(r["zero_gain_share"]) for r in rows if r["arm"] == "GRPO_B4_v5" and r["zero_gain_share"] != ""]
    ax_last = axes[1, 2]
    ax_last.text(
        0.03, 0.06,
        f"B4 v5 zero-gain grounding turns:\n70,740 / 190,112 = 37.21%\n(step range: {min(b4_zg)*100:.1f}% - {max(b4_zg)*100:.1f}%)",
        transform=ax_last.transAxes, fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff4f4", edgecolor="tab:red", alpha=0.9),
    )
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle(
        "51-Step RL Training Dynamics from Identical Frozen-Vision 4K Behavior SFT Checkpoint (Step 1 identical: reward 0.5527, crops 3.339)\n"
        "Both arms skip zero-advantage pure groups; dotted red lines mark B4 v5 full-state checkpoint resumes after steps 8 and 16",
        fontsize=10.5,
    )
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"fig_training_b4v5.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    make_eval_and_diagnostics()
    make_training_curves()
    print("Generated fig_eval_and_diagnostics.{png,pdf} and fig_training_b4v5.{png,pdf}")
