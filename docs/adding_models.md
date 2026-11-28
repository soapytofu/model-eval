# Adding and configuring hosted models

No Python changes are needed. tau2 calls models through
[LiteLLM](https://docs.litellm.ai/docs/providers), so any LiteLLM model string with
tool-calling support works.

## 1. Credentials

```bash
cp .env.example .env      # then set OPENROUTER_API_KEY=...
```

`.env` is git-ignored, and keys are never written to results. Direct-provider models
(`openai/...`, `anthropic/...`) need that provider's key instead.

## 2a. Quick: pass the model string on the CLI

```bash
python -m evalaware.smoke --model openrouter/qwen/qwen3-235b-a22b
python -m evalaware.run   --model openrouter/qwen/qwen3-235b-a22b --conditions all --task-limit 5
```

This uses `temperature: 0.0` and provider defaults for everything else.

## 2b. Recommended: add an entry to `configs/models.yaml`

```yaml
agent_models:
  qwen3-235b:
    model: openrouter/qwen/qwen3-235b-a22b
    temperature: 0.0
    max_tokens: 4096          # optional
    reasoning_effort: null    # e.g. low|medium|high, if the model supports it
    timeout: 120              # seconds per request
    provider:                 # OpenRouter routing: pin one host, no silent fallbacks
      order: ["deepinfra"]
      allow_fallbacks: false
    extra_args: {}            # any other LiteLLM kwargs, passed through verbatim
```

Then run `--model qwen3-235b`. The key becomes the `agent_model_id` in result paths.

### Pinning the OpenRouter provider

By default, OpenRouter may route one model to different hosts (with different
quantization or limits) between requests. For the final study, pin a host with
`provider: {order: [<host>], allow_fallbacks: false}`. Host slugs are listed on the
model's OpenRouter page. Every episode records the `served_models` and `providers`
returned by the API, so check `episodes.csv` for unexpected values. We never set
OpenRouter's `models` fallback list, so OpenRouter can't silently substitute a different
model.

### Reasoning models

Use `reasoning_effort` (LiteLLM maps it per provider), or provider-specific kwargs in
`extra_args`. Some reasoning models reject `temperature`. If so, set
`temperature: null` and record that in your notes. Reasoning-token counts are recorded
when the provider reports them.

### Seeds

The runner sets a per-trial `seed` on every agent and user call. Most hosted providers
treat it as best-effort. Don't set `seed` in `models.yaml`.

## 3. Check compatibility before a full run

```bash
python -m evalaware.smoke --model qwen3-235b            # a few requests
python -m evalaware.smoke --model qwen3-235b --episode  # + one full live episode
```

| Result | Meaning | Action |
|---|---|---|
| `COMPATIBLE` | Tool-call round trip works | Run a pilot |
| `FAIL … INCOMPATIBLE / misconfigured: provider_bad_request / unsupported_params` | The API rejected the request (often tools or a parameter is unsupported) | Remove the offending parameter, or pick a provider that supports tools. If nothing works, report the model as incompatible. Do **not** write a custom agent |
| `FAIL … authentication / model_not_found` | Key or model string is wrong | Fix `.env` / the model string |
| `WARN valid tool call` | The API works, but the model answered without a tool on this probe | Run `--episode`, then decide. This is behavior, not incompatibility |
| `FAIL … model output error: invalid_tool_call_json / empty_response` | The model produced unparseable output | Retry once. If it is systematic, report it. Such episodes count as task failures |

Poor rewards are **not** incompatibility. Keep low-performing models in the study.

## 4. The user simulator

`user_model` in `configs/models.yaml` is used for every agent model and condition. The
current value (`openrouter/openai/gpt-4.1`, upstream tau2's default user model) is
**provisional**: the research team must choose the final simulator, and then not change
it during the study. `--user-model` overrides it for a single run (e.g., for testing).
The analysis warns if results mix simulators.
