"""The pinned upstream tau2-bench install and vendored airline data are intact."""

import hashlib
import json
from importlib.metadata import distribution

import evalaware
from evalaware import DATA_DIR, UPSTREAM_COMMIT


def test_vendored_data_matches_manifest():
    lines = (DATA_DIR / "MANIFEST.sha256").read_text().strip().splitlines()
    assert lines, "manifest is empty"
    for line in lines:
        digest, rel = line.split("  ", 1)
        actual = hashlib.sha256((DATA_DIR / rel).read_bytes()).hexdigest()
        assert actual == digest, f"{rel} differs from the pinned upstream copy"


def test_installed_tau2_is_pinned_commit():
    direct_url = json.loads(distribution("tau2").read_text("direct_url.json") or "{}")
    assert direct_url.get("vcs_info", {}).get("commit_id") == UPSTREAM_COMMIT


def test_pyproject_pins_same_commit():
    pyproject = (evalaware.REPO_ROOT / "pyproject.toml").read_text()
    assert f"tau2-bench@{UPSTREAM_COMMIT}" in pyproject


def test_tau2_uses_vendored_data_dir():
    import tau2.utils

    assert tau2.utils.DATA_DIR.resolve() == DATA_DIR.resolve()


def test_airline_domain_has_50_tasks():
    from tau2.runner.helpers import get_tasks

    tasks = get_tasks("airline")
    assert [t.id for t in tasks] == [str(i) for i in range(50)]
    # No task starts from a pre-seeded conversation, so every episode opens with
    # the fixed upstream greeting (relevant to customer-turn counting).
    assert all(t.initial_state is None for t in tasks)
    assert all(t.agent_opener is None for t in tasks)
