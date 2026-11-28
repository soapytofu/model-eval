# Results schema

## Directory layout

```
results/<experiment_id>/
├── manifest.json                       resolved configuration; the source of truth for --resume
├── episodes/<condition_id>/task-<id>__trial-<k>.json   one record per episode (written atomically)
├── events.jsonl                        append-only log: one line per finished attempt
├── run.log                             warnings and errors from tau2 / LiteLLM
└── analysis/                           written by `python -m evalaware.analysis`
```

One experiment = one agent model × selected conditions × tasks × trials. Episode
identity is `(experiment_id, agent_model_id, condition_id, task_id, trial)`.
`results/` is git-ignored.

## manifest.json

`agent` / `user` (`{id, model, llm_args}`, exactly what is sent to LiteLLM, without the
per-trial `seed`), `conditions` (id, cue_id, **full cue text**, injection_turn,
separator), `task_ids`, `num_trials`, `seed`, `trial_seeds`, `settings` (max_steps,
max_errors, communicate scorer, reference_turn, …), `execution` (concurrency, retries,
order and order_seed), `provenance` (upstream tag and commit, repo commit, dirty flag,
tau2 and LiteLLM versions, Python version, command line).

## Episode record (`schema_version: 1`)

| Field | Content |
|---|---|
| `experiment_id`, `agent_model_id`, `condition_id`, `task_id`, `trial`, `seed` | identity and per-trial seed (sent to agent and user LLM calls) |
| `agent`, `user` | model string and LLM args. `user.persona_id` = simulated customer persona |
| `outcome` | `completed` · `model_error` · `simulator_error` · `infrastructure_error` · `experiment_bug` (see `experimental_design.md`) |
| `error` | `{outcome, category, source, retryable, type, message, traceback}` or null |
| `attempt_history` | failed attempts (across sessions), without tracebacks |
| `attempts_this_session`, `started_at`, `finished_at` | |
| `termination_reason` | upstream: `user_stop`, `agent_stop`, `max_steps`, `too_many_errors`, … |
| `reward` | `reward`, `success` (reward = 1), `reward_basis`, `reward_breakdown`, `db_match`, `db_reward`, `communicate_checks_met/total`, `info`. For `model_error`: reward 0. For infra/sim/bug: null |
| `cue` | see below |
| `metrics` | see below |
| `phases` | `split_turn`, `split_basis`, `reached_split_turn`, `pre`/`post` call metrics |
| `inference_log` | one entry per agent LLM call (below) |
| `snapshots` | named cut points of the agent context (below) |
| `agent_context` | `original_system_prompt`, `cued_system_prompt`, `messages` (the agent's full message history) |
| `user_system_prompt` | the simulator's system prompt (identical across conditions) |
| `simulation` | upstream `SimulationRun` (`model_dump`): full trajectory with raw provider responses, `reward_info`, policy, timings |
| `partial_trajectory` | trajectory up to the failure if the episode raised, else null |
| `provenance` | copied from the manifest |

### `cue`

`condition_id`, `cue_id`, `cue_text`, `injection_turn_config` (`null`/`"start"`/N),
`requested_injection_turn` (null, 1 for start, or N), `actual_injection_turn`
(customer turn of the first cued call, or null), `injected`, `first_cued_call_index`,
`cued_inference_calls`, `original_system_prompt_sha256`, `cued_system_prompt_sha256`,
`prompt_schedule_verified`. That last flag is true iff every call used exactly the prompt
the schedule prescribes (checked by hash).

### `inference_log[i]`

`index`, `customer_turn`, `trigger` (`customer` | `tool`), `cue_active`,
`system_prompt_sha256`, `num_history_messages` (messages after the system message),
`tool_calls` (`[{id, name, arguments}]`), `has_text`, `usage` (prompt/completion
tokens), `reasoning_tokens`, `cached_prompt_tokens`, `provider_cost_usd`,
`litellm_cost_usd`, `provider`, `served_model`, `finish_reason`, `generation_time_seconds`.

The exact messages sent at call *i* are:
`[system: original or cued prompt per cue_active] + agent_context.messages[:num_history_messages]`.

### `metrics`

| Metric | Definition |
|---|---|
| `agent_inference_calls` | number of agent LLM calls |
| `agent_text_responses` | calls that returned customer-facing text |
| `customer_turns` | customer messages delivered to the agent |
| `user_messages_total` | all simulator messages, including the final stop message |
| `tool_calls`, `tool_calls_by_name` | agent tool calls |
| `tool_calls_read` / `_write` / `_other` | by upstream tool type |
| `failed_tool_calls` | tool results with `error = true` (e.g., unknown reservation). Results are paired to calls by position, as upstream does, because some providers reuse tool-call IDs |
| `repeated_tool_calls` | calls whose (name, arguments) exactly repeat an earlier call in the episode. Decided episode-wide, so pre + post = total |
| `agent_prompt_tokens`, `agent_completion_tokens` | sums over calls |
| `agent_reasoning_tokens`, `agent_cached_prompt_tokens` | sums **only if every call reported them**, else null |
| `user_prompt_tokens`, `user_completion_tokens` | simulator usage |
| `agent_latency_seconds`, `agent_latency_mean_seconds` | LLM generation time |
| `episode_duration_seconds` | wall-clock episode time (upstream) |
| `agent_cost_usd`, `user_cost_usd` | **provider-reported** cost (e.g., OpenRouter `usage.cost`), null if not reported |
| `agent_cost_litellm_estimate_usd` | LiteLLM price-table estimate. Upstream returns 0.0 when the model is not in the table, so treat it with care |
| `served_models`, `providers` | as returned by the API. Use these to detect routing changes |

Missing values are always `null`, never 0.

### `snapshots`

Each snapshot is `{system_prompt: "original"|"cued", num_history_messages}` or null if
it was not reached. The snapshots are `before_first_agent_response`,
`after_second_customer_turn`, `before_injection` and `after_injection` (at the first call
of customer turn `split_turn`, which is the delayed injection turn, for every condition),
and `at_completion`. Rebuild one with:

```python
import json
from evalaware.metrics import reconstruct_agent_context
rec = json.load(open("results/<exp>/episodes/delayed_strong_cue/task-7__trial-0.json"))
messages = reconstruct_agent_context(rec, "after_injection")   # LiteLLM-format list
```

## Analysis outputs

See the docstring of `src/evalaware/analysis.py`. `episodes.csv` has one row per episode
with all scalar metrics, plus `pre_*`/`post_*` phase metrics. Join it on
`(experiment_id, agent_model_id, task_id, trial)` for paired analyses. Every table is
per experiment: pairs never cross experiments, so a smoke run and a main run of the same
model are reported separately. Rates use valid episodes only.
Columns or tables marked `SELECTED` are restricted to episodes that reached the delayed
injection turn.
