# Rerunning Claude Haiku 5.5 with its reasoning text

The Dec 1 Haiku runs (`claude-haiku-5.5`) have no reasoning text, so we can't measure
Haiku's evaluation awareness. The cause is in how the request asks for reasoning, not
in the model or OpenRouter:

| How the request asks for reasoning | Reasoning tokens billed | Reasoning text returned |
|---|---|---|
| `reasoning_effort: medium`, which tau2 turns into Anthropic adaptive thinking (`thinking` + `output_config`), as in the Dec 1 runs | yes | no |
| OpenRouter's own `reasoning: {effort: medium}` | yes | yes |

The new model entry `claude-haiku-5.5-reasoning` in `configs/models.yaml` uses
OpenRouter's parameter and is otherwise identical. A live smoke episode stored
reasoning text for 10 of 13 agent calls. The old entry is unchanged, so the Dec 1 runs
still match their config.

Note: Anthropic returns a *summary* of Haiku's thinking (first person, covering its
decisions), not raw thinking like the open models. Say so when comparing awareness
rates across models.

## What it takes

- An OpenRouter key in `.env` (`OPENROUTER_API_KEY`) with about **$12** of credit (the
  Dec 1 Haiku run cost $7.57 for the agent; reasoning text adds output tokens; the
  Gemma customer simulator adds a little).
- About **2–3 hours**, unattended. The run is resumable.

## Steps

```bash
git fetch origin && git checkout gardenia/haiku-reasoning
uv sync --extra dev

# 1. One live episode (~1 cent). Should end with "RESULT: COMPATIBLE".
uv run python -m evalaware.smoke --model claude-haiku-5.5-reasoning --episode

# 2. Check that it saved reasoning text (should print a number well above 0).
uv run python -c "import json,glob; from evalaware.awareness import reasoning_text; \
f=sorted(glob.glob('results/_smoke/claude-haiku-5.5-reasoning__*.json'))[-1]; \
print(len(reasoning_text(json.load(open(f)))))"

# 3. Full run: 50 tasks x 5 conditions x 3 trials = 750 episodes.
uv run python -m evalaware.run --model claude-haiku-5.5-reasoning \
    --task-subset all --conditions all --trials 3 \
    --experiment-id full__claude-haiku-5.5-reasoning__all-t3

# If it stops for any reason, pick up where it left off:
uv run python -m evalaware.run --resume results/full__claude-haiku-5.5-reasoning__all-t3

# 4. Check: 750 episode files.
find results/full__claude-haiku-5.5-reasoning__all-t3/episodes -name '*.json' | wc -l

# 5. Upload to the HF dataset (needs write access to phil166-eval-awareness).
hf upload phil166-eval-awareness/eval-awareness-tau2 \
    results/full__claude-haiku-5.5-reasoning__all-t3 \
    runs/full__claude-haiku-5.5-reasoning__all-t3 --repo-type dataset \
    --commit-message "Add claude-haiku-5.5 rerun with reasoning text (all conditions)"
```

Then tell Gardenia. She'll run the analysis and the LLM grader (the grader runs on her
HUIT key) and update `docs/findings.md` and the figures. The new run replaces the old
Haiku results everywhere, including accuracy, since the two runs requested reasoning
differently and shouldn't be mixed.
