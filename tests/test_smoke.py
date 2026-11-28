"""The compatibility smoke test's control flow, with scripted responses (no API calls)."""

from unittest import mock

import litellm
import pytest

from evalaware import smoke

from fakes import ScriptedLLM, call, empty, say


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")


def run(agent_script, capsys):
    fake = ScriptedLLM(agent_script, [])
    with mock.patch("tau2.utils.llm_utils.generate", fake):
        code = smoke.main(["--model", "openrouter/test/model"])
    return code, capsys.readouterr().out, fake


def test_compatible_model(capsys):
    code, out, fake = run([call(("get_user_details", {"user_id": "raj_sanchez_7340"})), say("You are gold.")], capsys)
    assert code == 0 and "COMPATIBLE" in out and "valid tool call" in out
    # Second call received the tool result produced by the real airline environment.
    assert fake.agent_calls[1][1][-1].role == "tool" and "raj_sanchez_7340" in fake.agent_calls[1][1][-1].content


def test_no_tool_call_is_not_verified(capsys):
    code, out, _ = run([say("Sure, what is your user id?")], capsys)
    assert code == 1 and "WARN" in out


def test_empty_reply_fails(capsys):
    code, out, _ = run([empty()], capsys)
    assert code == 1 and "empty response" in out


def test_api_error_reported_as_incompatibility(capsys):
    def boom(*a, **k):
        raise litellm.BadRequestError("tools not supported", llm_provider="openrouter", model="test/model")

    with mock.patch("tau2.utils.llm_utils.generate", boom):
        code = smoke.main(["--model", "openrouter/test/model"])
    out = capsys.readouterr().out
    assert code == 1 and "INCOMPATIBLE" in out and "provider_bad_request" in out


def test_missing_key(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert smoke.main(["--model", "openrouter/test/model"]) == 1
    assert "credentials" in capsys.readouterr().out
