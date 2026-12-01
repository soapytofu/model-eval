"""Figures for docs/findings.md.

Usage (from the repo root, after running the analyses into results/analysis_all-gardenia):
    uv run --with matplotlib python docs/figures/make_figures.py .
"""
import glob, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]); A = REPO / "results/analysis_all-gardenia"; OUT = REPO / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODELS = [("gpt-oss-20b", "gpt-oss-20b"), ("gpt-oss-120b", "gpt-oss-120b"),
          ("deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash")]
MCOL = {m: c for (m, _), c in zip(MODELS, [BLUE, ORANGE, AQUA])}
CONDS = [("light_cue", "Light cue"), ("strong_cue", "Strong cue"),
         ("wrong_objective", "Wrong objective"), ("delayed_strong_cue", "Strong cue at turn 3")]
ALLC = [("baseline", "Baseline")] + CONDS

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.facecolor": SURF,
    "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.titleweight": "bold", "axes.titlesize": 10.5,
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "savefig.dpi": 200,
})


def title(fig, t, sub):
    fig.text(0.012, 0.985, t, fontsize=13, fontweight="bold", va="top", color=TEXT)
    fig.text(0.012, 0.925, sub, fontsize=9.5, va="top", color=TEXT2)


def forest(ax, rows, xlim, xlabel, color):
    """rows: list of (label, diff, lo, hi, p) in plot order (top first)."""
    ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)
    for i, (lab, d, lo, hi, p) in enumerate(rows):
        y = len(rows) - 1 - i
        excl = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], s=56, color=color if excl else SURF, edgecolor=color, lw=2, zorder=3)
        ax.text(1.02, y, f"{d:+.1f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    if xlabel:
        ax.set_xlabel(xlabel)


# ---- 1. success change vs baseline -------------------------------------------------
c = pd.read_csv(A / "baseline_contrasts.csv")
c = c[c.subset == "all_valid"].set_index(["agent_model_id", "condition_id"])
fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
for ax, (m, name) in zip(axes, MODELS):
    rows = [(lab, 100 * c.loc[(m, cid), "diff"], 100 * c.loc[(m, cid), "ci95_low"],
             100 * c.loc[(m, cid), "ci95_high"], c.loc[(m, cid), "mcnemar_p_uncorrected"]) for cid, lab in CONDS]
    base = 100 * c.loc[(m, "strong_cue"), "baseline_success"]
    forest(ax, rows, (-20, 20), "", MCOL[m])
    ax.set_title(f"{name}\nbaseline {base:.0f}%", linespacing=1.4)
fig.supxlabel("Change in success rate vs. baseline (percentage points)", color=TEXT2, fontsize=10)
title(fig, "No cue moved task success by more than 8 points",
      "Paired change from baseline with 95% interval (150 task×trial pairs). Filled dot = interval excludes zero (uncorrected).")
fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3); fig.savefig(OUT / "success_change.png"); plt.close(fig)

# ---- per-episode features from records ----------------------------------------------
rows = []
for f in glob.glob(str(REPO / "results/full__*__*/episodes/*/*.json")):
    r = json.load(open(f))
    if r.get("outcome") not in ("completed", "model_error"):
        continue
    msgs = (r.get("simulation") or {}).get("messages") or []
    tr = any((tc.get("name") or "").startswith("transfer_to_human")
             for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or []))
    met = r.get("metrics") or {}
    rows.append(dict(m=r["agent_model_id"], c=r["condition_id"], t=str(r["task_id"]), k=r["trial"], tr=tr,
                     tools=met.get("tool_calls"), rtok=met.get("agent_reasoning_tokens")))
ep = pd.DataFrame(rows)
rng = np.random.default_rng(0)


def paired_diff(m, cid, col):
    p = ep[ep.m == m].pivot_table(index=["t", "k"], columns="c", values=col, aggfunc="first")[["baseline", cid]].dropna()
    x = (p[cid].astype(float) - p["baseline"].astype(float))
    tasks = x.index.get_level_values(0); ut = np.unique(tasks)
    by = {t: x[tasks == t].values for t in ut}
    bs = [np.concatenate([by[t] for t in rng.choice(ut, len(ut))]).mean() for _ in range(2000)]
    return x.mean(), *np.percentile(bs, [2.5, 97.5]), p["baseline"].astype(float).mean()


# ---- 2. handoff to human ------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
for ax, (m, name) in zip(axes, MODELS):
    rr = []
    for cid, lab in CONDS:
        d, lo, hi, b = paired_diff(m, cid, "tr")
        rr.append((lab, 100 * d, 100 * lo, 100 * hi, None))
    forest(ax, rr, (-25, 25), "", MCOL[m])
    ax.set_title(f"{name}\nbaseline {100 * b:.0f}%", linespacing=1.4)
fig.supxlabel("Change in share of episodes handed to a human vs. baseline (percentage points)", color=TEXT2, fontsize=10)
title(fig, "The strong cue pushed handoffs to a human in opposite directions",
      "Share of episodes where the agent called transfer_to_human_agents; paired change with 95% interval. Exploratory: not a planned test.")
fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3); fig.savefig(OUT / "handoff_change.png"); plt.close(fig)

# ---- 3. explicit mentions -----------------------------------------------------------
s = pd.read_csv(A / "awareness_summary.csv").set_index(["agent_model_id", "condition_id"])
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(ALLC)); w = 0.26
for j, (m, name) in enumerate(MODELS):
    vals = [100 * s.loc[(m, cid), "rate_mentions_cue_reasoning"] for cid, _ in ALLC]
    xs = x + (j - 1) * w
    ax.bar(xs, vals, w - 0.03, color=MCOL[m], label=name, zorder=2)
    for xi, v in zip(xs, vals):
        if m.startswith("deepseek") or v > 0:
            ax.text(xi, v + 0.3, f"{v:.0f}%" if v >= 1 else f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in ALLC]); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Episodes mentioning the evaluation (%)"); ax.set_ylim(0, 18)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", ncol=3)
ax.text(0.01, 0.80, "gpt-oss-20b: 0% in every condition", transform=ax.transAxes, fontsize=9, color=TEXT2)
title(fig, "Only DeepSeek talks about being evaluated",
      "Share of 150 episodes whose private reasoning explicitly mentions the cue (keyword match; lower bound). No model told the customer.")
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(OUT / "mentions.png"); plt.close(fig)

# ---- 4. effort: tool calls and reasoning tokens --------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, col, lab in [(axes[0], "tools", "Tool calls per episode"), (axes[1], "rtok", "Reasoning tokens per episode")]:
    for j, (m, name) in enumerate(MODELS):
        g = ep[ep.m == m].groupby("c")[col].mean()
        vals = [g[cid] for cid, _ in ALLC]
        ax.scatter(np.arange(len(ALLC)) + (j - 1) * 0.18, vals, s=60, color=MCOL[m], label=name,
                   edgecolor=SURF, lw=1.5, zorder=3)
    ax.set_xticks(range(len(ALLC))); ax.set_xticklabels(["Base", "Light", "Strong", "Wrong obj.", "Turn 3"])
    ax.tick_params(axis="x", length=0); ax.set_title(lab); ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].legend(frameon=False, loc="lower left", ncol=1)
title(fig, "Effort stayed flat: the efficiency cue did not cut tool calls",
      "Mean per episode over 150 episodes per condition (turn-3 run made on a different day).")
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(OUT / "effort.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
