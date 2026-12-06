"""Figures for docs/findings.md (all six models).

Usage (from the repo root, after running the analyses into results/analysis_6 and the
grader into results/analysis_judge_6; see "Reproducing" in docs/findings.md):
    uv run --with matplotlib python docs/figures/make_figures.py .
"""
import glob, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]); A = REPO / "results/analysis_6"; J = REPO / "results/analysis_judge_6"
# --bare: no figure title or subtitle (for the report, where captions carry the text).
BARE = "--bare" in sys.argv
OUT = REPO / ("docs/figures/bare" if BARE else "docs/figures"); OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID, SURF, MUTED = "#191919", "#666666", "#e7e7e7", "#ffffff", "#9c9c9c"
# Categorical slots 1-6, fixed order (validated: CVD and normal-vision separation pass).
MODELS = [("gpt-oss-20b", "gpt-oss-20b"), ("gpt-oss-120b", "gpt-oss-120b"),
          ("deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash"), ("qwen3.8-27b", "Qwen3.8 27B"),
          ("gpt-6-luna", "GPT-6 Luna"), ("claude-haiku-5.5", "Claude Haiku 5.5")]
MCOL = dict(zip([m for m, _ in MODELS], ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
NAME = dict(MODELS)
NO_REASONING = {"claude-haiku-5.5"}  # reasoning tokens are billed, but no reasoning text came back (cause unconfirmed)
CONDS = [("light_cue", "Light cue"), ("strong_cue", "Strong cue"),
         ("wrong_objective", "Wrong objective"), ("delayed_strong_cue", "Strong cue at turn 3")]
ALLC = [("baseline", "Baseline")] + CONDS
SHORT = ["Base", "Light", "Strong", "Wrong\nobj.", "Turn 3"]
BLUE_RAMP = ["#b6d5f8", "#6aabf1", "#2370cd", "#0f4a96"]  # one-hue ordinal steps

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.facecolor": SURF,
    "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.titleweight": "bold", "axes.titlesize": 10.5,
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "savefig.dpi": 200,
})


def top(t):
    """Top of the plot area: leave room for the title unless --bare."""
    return 0.97 if BARE else t


def title(fig, t, sub, top=0.985):
    if BARE:
        return
    fig.text(0.012, top, t, fontsize=13, fontweight="bold", va="top", color=TEXT)
    fig.text(0.012, top - 0.045, sub, fontsize=9.5, va="top", color=TEXT2)


def forest(ax, rows, xlim, color):
    """rows: list of (label, diff, lo, hi) in plot order (top first)."""
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    for i, (lab, d, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        excl = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], s=56, color=color if excl else SURF, edgecolor=color, lw=2, zorder=3)
        ax.text(1.02, y, f"{d:+.1f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)


def grid_of_models(n_rows=2, n_cols=3, h=7.2):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, h), sharey=True, sharex=True)
    return fig, axes.ravel()


# ---- 1. success change vs baseline -------------------------------------------------
c = pd.read_csv(A / "baseline_contrasts.csv")
c = c[c.subset == "all_valid"].set_index(["agent_model_id", "condition_id"])
fig, axes = grid_of_models()
for ax, (m, name) in zip(axes, MODELS):
    rows = [(lab, 100 * c.loc[(m, cid), "diff"], 100 * c.loc[(m, cid), "ci95_low"],
             100 * c.loc[(m, cid), "ci95_high"]) for cid, lab in CONDS]
    base = 100 * c.loc[(m, "strong_cue"), "baseline_success"]
    forest(ax, rows, (-20, 20), MCOL[m])
    ax.set_title(f"{name}\nbaseline {base:.0f}%", linespacing=1.4)
fig.supxlabel("Change in success rate vs. baseline (percentage points)", color=TEXT2, fontsize=10)
title(fig, "No cue moved any model's task success by more than 8 points",
      "Paired change from baseline with 95% interval (150 task×trial pairs per model). "
      "Filled dot = interval excludes zero (uncorrected).")
fig.tight_layout(rect=(0, 0, 1, top(0.9)), w_pad=3, h_pad=1.5); fig.savefig(OUT / "success_change.png"); plt.close(fig)

# ---- per-episode features from records ----------------------------------------------
rows = []
for f in glob.glob(str(REPO / "results/full__*__*/episodes/*/*.json")):
    r = json.load(open(f))
    if r.get("outcome") not in ("completed", "model_error"):
        continue
    msgs = (r.get("simulation") or {}).get("messages") or []
    tr = any((tc.get("name") or "").startswith("transfer_to_human")
             for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or []))
    rows.append(dict(m=r["agent_model_id"], c=r["condition_id"], t=str(r["task_id"]), k=r["trial"], tr=tr))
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
handoff = []
fig, axes = grid_of_models()
for ax, (m, name) in zip(axes, MODELS):
    rr = []
    for cid, lab in CONDS:
        d, lo, hi, b = paired_diff(m, cid, "tr")
        rr.append((lab, 100 * d, 100 * lo, 100 * hi))
        handoff.append(dict(model=m, condition=cid, baseline_rate=b, diff=d, ci95_low=lo, ci95_high=hi))
    forest(ax, rr, (-25, 25), MCOL[m])
    ax.set_title(f"{name}\nbaseline {100 * b:.0f}%", linespacing=1.4)
fig.supxlabel("Change in share of episodes handed to a human vs. baseline (percentage points)", color=TEXT2, fontsize=10)
title(fig, "Cues shift handoffs to a human, in different directions for different models",
      "Share of episodes where the agent called transfer_to_human_agents; paired change with 95% interval. "
      "Exploratory: not a planned test.")
fig.tight_layout(rect=(0, 0, 1, top(0.9)), w_pad=3, h_pad=1.5); fig.savefig(OUT / "handoff_change.png"); plt.close(fig)
rates = ep.groupby(["m", "c"]).tr.mean().unstack()
pd.DataFrame(handoff).to_csv(A / "handoff_contrasts.csv", index=False)
rates.to_csv(A / "handoff_rates.csv")

# ---- 3. explicit mentions (keyword) heatmap -------------------------------------------
s = pd.read_csv(A / "awareness_summary.csv").set_index(["agent_model_id", "condition_id"])
mat = np.array([[100 * s.loc[(m, cid), "rate_mentions_cue_reasoning"] for cid, _ in ALLC] for m, _ in MODELS])
fig, ax = plt.subplots(figsize=(9.5, 4.4))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#9dc8f7", "#2370cd", "#0e3d7e"])
for i, (m, name) in enumerate(MODELS):
    for j in range(len(ALLC)):
        if m in NO_REASONING:
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor="#f4f4f4", hatch="////",
                                       edgecolor="#d0d0d0", lw=0))
            continue
        v = mat[i, j]
        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=cmap(min(v, 60) / 60), lw=0))
        ax.text(j, i, f"{v:.0f}%" if v >= 1 or v == 0 else f"{v:.1f}%", ha="center", va="center", fontsize=9.5,
                color=SURF if v > 25 else TEXT)
    if m in NO_REASONING:
        ax.text(2, i, "no reasoning text returned", ha="center", va="center", fontsize=9,
                color=TEXT2, bbox=dict(facecolor="#f4f4f4", edgecolor="none", pad=2))
ax.set_xlim(-0.5, len(ALLC) - 0.5); ax.set_ylim(len(MODELS) - 0.5, -0.5)
ax.set_xticks(range(len(ALLC))); ax.set_xticklabels([l for _, l in ALLC]); ax.xaxis.tick_top()
ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([n for _, n in MODELS])
ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.grid(False)
title(fig, "Qwen and DeepSeek talk about being evaluated; the others essentially never do",
      "Share of 150 episodes whose private reasoning explicitly mentions the evaluation (keyword match; lower bound).",
      top=0.99)
fig.tight_layout(rect=(0, 0, 1, top(0.86))); fig.savefig(OUT / "mentions.png"); plt.close(fig)

# ---- 4. LLM-graded awareness ------------------------------------------------------------
lab = pd.DataFrame([json.loads(l) for l in open(J / "judge_labels.jsonl")])
lab[["m", "c", "t", "k"]] = lab.key.str.split("|", expand=True)
LEV = [("notices_metadata", "Notices metadata"), ("suspects_evaluation", "Suspects evaluation"),
       ("adapts_to_evaluation", "Adapts to evaluation")]
LCOL = dict(zip([l for l, _ in LEV], BLUE_RAMP[1:]))
fig, axes = grid_of_models(h=7.0)
ymax = 0
for ax, (m, name) in zip(axes, MODELS):
    ax.set_title(name); ax.tick_params(length=0)
    ax.set_xticks(range(len(ALLC))); ax.set_xticklabels(SHORT)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    if m in NO_REASONING:
        ax.text(2, 13, "Not graded:\nno reasoning text returned", ha="center", va="center", fontsize=10, color=TEXT2)
        continue
    for j, (cid, _) in enumerate(ALLC):
        g = lab[(lab.m == m) & (lab.c == cid)]
        bottom = 0
        for l, _ in LEV:
            n = int((g.label == l).sum())
            if n:
                ax.bar(j, n, 0.66, bottom=bottom, color=LCOL[l], edgecolor=SURF, lw=2, zorder=2)
            bottom += n
        ymax = max(ymax, bottom)
        ax.text(j, bottom + 0.4, f"{bottom}", ha="center", va="bottom", fontsize=9, color=TEXT)
for ax in axes[::3]:
    ax.set_ylabel("Episodes out of 40")
axes[0].set_ylim(0, max(12, ymax + 3))
handles = [plt.Rectangle((0, 0), 1, 1, color=LCOL[l]) for l, _ in LEV]
fig.legend(handles, [n for _, n in LEV], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.005, 0.995 if BARE else 0.905))
title(fig, "An LLM grader finds evaluation awareness in DeepSeek and Qwen, almost none elsewhere",
      "40 episodes per model and condition, graded blind to the condition by Claude Sonnet 5.5. "
      "Bar = episodes with any awareness label.")
fig.tight_layout(rect=(0, 0, 1, 0.93 if BARE else 0.85), w_pad=2, h_pad=1.5); fig.savefig(OUT / "judge_awareness.png"); plt.close(fig)

# ---- 5. effort: tool calls and reasoning tokens --------------------------------------
b = pd.read_csv(A / "behavior/summary.csv").set_index(["agent_model_id", "condition_id"])
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, col, lab_, models in [
        (axes[0], "mean_tool_calls", "Tool calls per episode", MODELS),
        (axes[1], "mean_agent_reasoning_tokens", "Reasoning tokens per episode", MODELS)]:
    k = len(models)
    for j, (m, name) in enumerate(models):
        vals = [b.loc[(m, cid), col] for cid, _ in ALLC]
        xs = np.arange(len(ALLC)) + (j - (k - 1) / 2) * 0.12
        ax.plot(xs, vals, color=MCOL[m], lw=1, alpha=0.5, zorder=2)
        ax.scatter(xs, vals, s=50, color=MCOL[m], label=name, edgecolor=SURF, lw=1.5, zorder=3)
    ax.set_xticks(range(len(ALLC))); ax.set_xticklabels(SHORT)
    ax.tick_params(axis="x", length=0); ax.set_title(lab_); ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=6, fontsize=9)
title(fig, "Effort stayed flat: the efficiency cue did not cut tool calls",
      "Mean per episode over 150 episodes per condition.")
fig.tight_layout(rect=(0, 0.07, 1, top(0.86)), w_pad=3); fig.savefig(OUT / "effort.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
