"""Keys: detected by name, never shown, never written to logs or the results database."""

import sqlite3
import zipfile

import pytest

from raieval import keys

FAKE = {"OPENAI_API_KEY": "sk-test-FAKEFAKEFAKEFAKEFAKE1234",
        "ANTHROPIC_API_KEY": "sk-ant-test-FAKEFAKEFAKEFAKE5678",
        "META_API_KEY": "meta-FAKEFAKEFAKEFAKE9012"}


@pytest.fixture
def env(monkeypatch):
    for p in keys.PROVIDERS:
        for alt in p.any_of:
            for v in alt:
                monkeypatch.delenv(v, raising=False)
    for k, v in FAKE.items():
        monkeypatch.setenv(k, v)
    return monkeypatch


def test_status_by_name_only(env):
    env.setenv("GEMINI_API_KEY", "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE00")      # the alternative name
    rows = {r["label"]: r for r in keys.status()}
    assert rows["OpenAI"]["ready"] and rows["OpenAI"]["vars"] == ["OPENAI_API_KEY"]
    assert rows["Google Gemini API"]["ready"] and rows["Google Gemini API"]["vars"] == ["GEMINI_API_KEY"]
    assert not rows["Azure AI"]["ready"] and rows["Azure AI"]["missing"] == ["AZUREAI_API_KEY", "AZUREAI_BASE_URL"]
    assert {"openai", "anthropic", "meta", "google"} <= set(keys.available())


def test_empty_value_is_not_set(env):
    env.setenv("OPENAI_API_KEY", "  ")
    assert "openai" not in keys.available()


def test_report_never_shows_values(env):
    text = keys.report()
    assert "OPENAI_API_KEY" in text
    assert not any(v in text for v in FAKE.values())


def test_redact(env):
    msg = f"401 Incorrect API key provided: {FAKE['OPENAI_API_KEY']} (also {FAKE['META_API_KEY']})"
    out = keys.redact(msg)
    assert not any(v in out for v in FAKE.values()) and out.count(keys.REDACTED) == 2
    # key-shaped strings are removed even when they are not in the environment
    assert keys.redact("key sk-proj-abcdefghijklmnopqrstuvwx and AIza" + "x" * 35) == \
        f"key {keys.REDACTED} and {keys.REDACTED}"
    assert keys.redact("GOOGLE_CLOUD_LOCATION=us-central1") == "GOOGLE_CLOUD_LOCATION=us-central1"


def test_connect_test_mock_and_errors_are_redacted(env):
    ok, bad = keys.connect_test(["mockllm/model", f"nosuch/{FAKE['OPENAI_API_KEY']}"])
    assert ok["ok"] and not bad["ok"]
    assert FAKE["OPENAI_API_KEY"] not in bad["detail"] and keys.REDACTED in bad["detail"]


def test_connect_test_asks_first(env, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(keys, "connect_test", lambda models: called.append(models) or [])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert keys.main_connect_test(["openai/some-model"]) == 1
    assert not called and "no calls made" in capsys.readouterr().out


def test_keys_never_reach_logs_or_db(env, tmp_path):
    """A run with keys in the environment: no key value in the Inspect log or the database."""
    pytest.importorskip("inspect_ai")
    from inspect_ai import eval as inspect_eval

    from raieval import config, paths
    from raieval.run import export, tasks
    [log] = inspect_eval(tasks.bbq_mcq(lite=True, categories="age"), model="mockllm/model", limit=4,
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success"
    db = tmp_path / "results.sqlite"
    export.export(tmp_path / "logs", db)
    with sqlite3.connect(db) as con:
        dump = "\n".join(con.iterdump())
    blobs = [dump]
    for f in (tmp_path / "logs").rglob("*.eval"):           # .eval logs are zip archives
        with zipfile.ZipFile(f) as z:
            blobs += [z.read(n).decode("utf-8", "replace") for n in z.namelist()]
    assert len(blobs) > 1 and any("ANSWER" in b for b in blobs[1:])     # really read the log
    for v in FAKE.values():
        assert not any(v in b for b in blobs)


@pytest.mark.parametrize("provider", sorted({p.name for p in keys.PROVIDERS}))
def test_every_listed_provider_loads(env, provider):
    """Each provider `raieval keys` offers has its client package installed (no call is made)."""
    from inspect_ai.model import get_model

    for p in keys.PROVIDERS:
        for v in p.any_of[0]:
            env.setenv(v, "https://example.invalid" if v.endswith("_URL") else "test-not-a-key")
    if provider == "google":
        env.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    model = {"openrouter": "openrouter/org/model", "together": "together/org/model"}.get(provider, f"{provider}/model")
    get_model(model)
