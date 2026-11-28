# Upstream τ²-Bench integration

## Pinned version

| | |
|---|---|
| Repository | https://github.com/sierra-research/tau2-bench |
| Release | `v2.0.0` |
| Commit | `989d3285ae669e49503324bdb9981bf14fccedeb` (2026-10-19) |
| License | MIT (Copyright (c) 2025 Sierra Research) — see `data/LICENSE-tau2-bench` |

We chose the tagged v2.0.0 release over the newer `main` (`768f3d8`, 2026-11-20). The
153 commits since the tag do not touch the airline domain, `LLMAgent`, the
orchestrator, the user simulator or the evaluator. They only add voice/leaderboard
submissions and small LiteLLM compatibility shims. A tagged release is easier to cite.

## Strategy: pinned git dependency + vendored data subset

**Code.** `tau2` is a normal dependency in `pyproject.toml`, pinned by commit:

```toml
"tau2 @ git+https://github.com/sierra-research/tau2-bench@989d3285ae669e49503324bdb9981bf14fccedeb"
```

`uv sync` (or `pip install -e .`) installs exactly that commit. `uv.lock` additionally
pins every transitive dependency, including LiteLLM (1.82.6), which matters for provider
behaviour. **We do not modify any upstream code.** Our experimental layer imports and
subclasses upstream classes.

**Data.** The installed `tau2` wheel contains only the Python package, not upstream's
1.3 GB `data/` directory (mostly voice and multilingual assets). We vendor the six files
an English, text-mode airline run needs into `data/tau2/` (~7 MB), byte-for-byte, with
SHA-256 checksums in `data/MANIFEST.sha256`:

- `domains/airline/{db.json, policy.md, tasks.json, split_tasks.json}`
- `multilingual/en/{pack.yaml, airline_metadata_en.json}` — tau2 v2 resolves every run
  through a language pack. English is the canonical pack, and it supplies the simulated
  customer's persona.

`import evalaware` sets `TAU2_DATA_DIR` to this directory before tau2 is imported.
`tests/test_upstream.py` verifies the checksums, that the installed tau2 is the pinned
commit, and that the airline domain has exactly 50 tasks.

### Alternatives considered

- **Git submodule** — this would also give upstream's data, but every teammate would
  clone ~1.3 GB, and it adds `git submodule` steps to onboarding.
- **Vendoring the code** — larger diff surface, and harder to see that upstream logic
  is unmodified.

## What we reuse from upstream (unchanged)

| Component | Upstream location |
|---|---|
| Airline tasks, DB, policy, tools | `tau2.domains.airline` + vendored data |
| Agent harness | `tau2.agent.llm_agent.LLMAgent` (we subclass it) |
| User simulator | `tau2.user.user_simulator.UserSimulator` |
| Environment and tool execution | `tau2.environment` |
| Orchestration | `tau2.orchestrator.Orchestrator` via `tau2.runner.build_text_orchestrator` |
| Evaluation / reward | `tau2.runner.run_simulation` → `tau2.evaluator.evaluate_simulation` |
| LLM providers | `tau2.utils.llm_utils.generate` → LiteLLM |
| Trial seeds | same derivation as `tau2.runner.batch.prepare_batch` |

## Bumping the pin

1. Update the commit in `pyproject.toml`, `src/evalaware/__init__.py` (`UPSTREAM_COMMIT`)
   and `data/UPSTREAM.md`.
2. Re-vendor the data from a checkout at the new commit:
   `python scripts/vendor_upstream_data.py /path/to/tau2-bench`.
3. `uv lock && uv sync --extra dev && uv run pytest`.
4. Don't mix results from different pins in one analysis. Every episode records
   `upstream_commit`.
