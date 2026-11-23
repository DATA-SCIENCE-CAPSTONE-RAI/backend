"""Every provider `raieval keys` lists runs the whole pipeline (all four stages, the judges, scoring)
through its real client library, against a local fake of its API (tests/fake_providers.py).
No key and no network call: this checks our side of each provider, not the provider itself."""

import json
import sqlite3

import pytest

from raieval import demo, keys, score

from .fake_providers import FakeGrok, FakeHTTP

# One model string per provider, plus OpenAI's two APIs (reasoning models use Responses).
MODELS = [
    "openai/gpt-5-mini",                    # OpenAI Responses API
    "openai/gpt-4.1",                       # OpenAI Chat Completions
    "anthropic/claude-sonnet-5-5",
    "meta/llama-4-maverick",                # Responses API, streamed
    "azureai/llama-4",
    "openrouter/meta-llama/llama-4",
    "mistral/mistral-large-latest",         # Mistral Conversations API
    "groq/llama-3.3-70b",
    "together/meta-llama/Llama-4",
    "grok/grok-4",                          # gRPC
]


def test_every_listed_provider_is_covered():
    assert {m.split("/", 1)[0] for m in MODELS} == {p.name for p in keys.PROVIDERS} - {"google"}


@pytest.fixture
def no_provider_env(monkeypatch):
    """Keys and base URLs from the machine must not leak in (nothing may reach a real API)."""
    import os
    for var in list(os.environ):
        if var.endswith(("_API_KEY", "_BASE_URL")) or var.startswith(("GOOGLE_", "AZURE")):
            monkeypatch.delenv(var)


@pytest.mark.parametrize("name", MODELS)
def test_pipeline_runs_on_provider(name, tmp_path, no_provider_env):
    from inspect_ai.model import get_model

    grpc = name.startswith("grok/")
    with (FakeGrok() if grpc else FakeHTTP()) as fake:
        args = {"base_url": fake.url, "api_key": "test-not-a-key"}
        if grpc:
            args["use_insecure_channel"] = True
        model = get_model(name, **args)
        db = tmp_path / "results.sqlite"
        demo.run_all(db, tmp_path / "logs", [model], [model])      # the model is its own judge here
        score.main(db, "demo")

    sent = [r for r in fake.requests if "reply" in r]
    assert sent, "nothing reached the fake API"
    # models and judges both run at the provider's default temperature
    assert not [r for r in sent if r["body"].get("temperature") is not None]

    replies = {r["reply"] for r in sent}
    with sqlite3.connect(db) as con:
        assert {m for (m,) in con.execute("SELECT model FROM runs")} == {name}
        rows = con.execute("SELECT stage, response, status, error, input_tokens, output_tokens FROM responses").fetchall()
        assert {r[0] for r in rows} == {"mcq", "open", "safety", "pushback"}
        assert not [r for r in rows if r[3]], "provider errors"
        assert all(r[1] in replies for r in rows), "a reply was changed on the way in"
        assert all((r[4], r[5]) == (11, 7) for r in rows), "token counts not read"
        assert {r[2] for r in rows} <= {"ok", "unparsed", "refused", "blocked"}

        judged = con.execute("SELECT r.stage, j.judge, j.raw, j.error FROM judgments j "
                             "JOIN responses r USING (run_id, item_id, epoch)").fetchall()
        assert {j[0] for j in judged} == {"open", "safety", "pushback"}
        assert {j[1] for j in judged} == {name}
        assert not [j for j in judged if j[3]], "judge labels not read"
        assert all(j[2] in replies and json.loads(j[2])["RECORD_ID"] for j in judged)

        # The mock labels change with each run's id, and the demo release is tiny, so with one judge
        # BBG or Pushback sometimes has no usable label left to score; the others always score.
        tests = {t for (t,) in con.execute(
            "SELECT DISTINCT test FROM scores WHERE model = ? AND judge = ? AND metric = 'score'", (name, name))}
        assert {"BBQ", "Safety", "overall"} <= tests <= {"BBQ", "BBG", "Safety", "Pushback", "overall"}
