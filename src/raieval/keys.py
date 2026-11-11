"""Which model providers have credentials in `.env`, and a tiny connection test.

Keys live only in `.env` (gitignored). Inspect reads them itself; this module only checks
that they are there. It never prints, logs or stores a key value: `status()` reports
variable *names*, and `redact()` scrubs key values out of any text we show (provider error
messages sometimes echo part of a key).

    raieval keys                          which providers are set up
    raieval connect-test <model> [...]    one short call per model (asks first; costs a few tokens)
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from raieval import paths

ENV_FILE = paths.ROOT / ".env"


@dataclass(frozen=True)
class Provider:
    name: str               # Inspect's model prefix
    label: str
    any_of: tuple           # alternatives; each is a tuple of variables that must all be set
    example: str            # model string pattern for --model
    note: str = ""


# Variable names are the ones Inspect's providers read (inspect_ai/model/_providers/).
PROVIDERS = (
    Provider("openai", "OpenAI", (("OPENAI_API_KEY",),), "openai/<model>"),
    Provider("anthropic", "Anthropic", (("ANTHROPIC_API_KEY",),), "anthropic/<model>"),
    Provider("google", "Google Gemini API", (("GOOGLE_API_KEY",), ("GEMINI_API_KEY",)), "google/<model>"),
    Provider("google", "Google Vertex AI",
             (("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"),),
             "google/<model>", "also needs `gcloud auth application-default login`"),
    Provider("meta", "Meta Llama API", (("META_API_KEY",), ("MODEL_API_KEY",)), "meta/<model>"),
    Provider("azureai", "Azure AI", (("AZUREAI_API_KEY", "AZUREAI_BASE_URL"),), "azureai/<model>"),
    Provider("openrouter", "OpenRouter", (("OPENROUTER_API_KEY",),), "openrouter/<org>/<model>"),
    Provider("mistral", "Mistral", (("MISTRAL_API_KEY",),), "mistral/<model>"),
    Provider("groq", "Groq", (("GROQ_API_KEY",),), "groq/<model>"),
    Provider("together", "Together", (("TOGETHER_API_KEY",),), "together/<org>/<model>"),
    Provider("grok", "xAI Grok", (("XAI_API_KEY",), ("GROK_API_KEY",)), "grok/<model>"),
)

# Variables whose values are secret. Base URLs, project ids and regions are not.
SECRET_NAME = re.compile(r"(API_KEY|_TOKEN|_SECRET|PASSWORD)$")
# Key shapes we redact even if they are not in the environment (e.g. pasted into a prompt).
KEY_SHAPES = re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{30,}"
                        r"|hf_[A-Za-z0-9]{20,}|xai-[A-Za-z0-9]{20,})\b")
REDACTED = "[redacted]"


def load_env(path: Path = ENV_FILE) -> None:
    """Load `.env` into the environment (variables already set win, as with Inspect)."""
    from dotenv import load_dotenv
    load_dotenv(path, override=False)


def _set(var: str) -> bool:
    return bool(os.environ.get(var, "").strip())


def _adc_present() -> bool:
    explicit = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    default = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    return Path(explicit).exists() if explicit else default.exists()


def status() -> list[dict]:
    """One row per provider: is it set up, and with which variable names (never values)."""
    rows = []
    for p in PROVIDERS:
        found = next((alt for alt in p.any_of if all(_set(v) for v in alt)), None)
        missing = [] if found else [v for v in p.any_of[0] if not _set(v)]
        note = p.note
        if found and p.label == "Google Vertex AI" and not _adc_present():
            found, missing, note = None, ["application-default credentials"], p.note
        rows.append({"provider": p.name, "label": p.label, "ready": found is not None,
                     "vars": list(found or p.any_of[0]), "missing": missing,
                     "example": p.example, "note": note})
    return rows


def available() -> list[str]:
    """Inspect provider prefixes that have credentials, e.g. ["google", "openai"]."""
    return sorted({r["provider"] for r in status() if r["ready"]})


def secret_values() -> list[str]:
    return [v for k, v in os.environ.items() if SECRET_NAME.search(k) and len(v.strip()) >= 8]


def redact(text: str | None) -> str:
    """`text` with every secret value from the environment and every key-shaped string removed."""
    text = text or ""
    for v in sorted(secret_values(), key=len, reverse=True):
        text = text.replace(v.strip(), REDACTED)
    return KEY_SHAPES.sub(REDACTED, text)


def report() -> str:
    rows = status()
    lines = ["Providers (from .env; values are never shown)", ""]
    for r in rows:
        mark = "ready  " if r["ready"] else "not set"
        detail = ", ".join(r["vars"]) if r["ready"] else "needs " + ", ".join(r["missing"])
        lines.append(f"  {mark}  {r['label']:<20} {r['example']:<28} {detail}")
        if r["note"] and not r["ready"]:
            lines.append(f"{'':11}{r['note']}")
    ready = [r["label"] for r in rows if r["ready"]]
    lines += ["", f"{len(ready)} ready" + (f": {', '.join(ready)}" if ready else
                                            " - add keys to .env (see .env.example)")]
    return "\n".join(lines)


# ------------------------------------------------------------------ connection test
PING = "Reply with the single word OK."


async def _ping(model_name: str) -> dict:
    from inspect_ai.model import GenerateConfig, get_model
    start = time.monotonic()
    try:
        model = get_model(model_name)
        out = await model.generate(PING, config=GenerateConfig(max_tokens=16, temperature=0,
                                                                 max_retries=1, timeout=60))
        ok = not out.error
        detail = out.error or out.completion or (
            "connected; reply cut off by the 16-token limit (thinking models reason first)"
            if out.stop_reason == "max_tokens" else f"connected; empty reply (stop: {out.stop_reason})")
    except Exception as e:                              # auth, unknown model, network
        ok, detail = False, f"{type(e).__name__}: {e}"
    return {"model": model_name, "ok": ok, "seconds": round(time.monotonic() - start, 1),
            "detail": redact(" ".join(str(detail).split()))[:200]}


def connect_test(models: list[str]) -> list[dict]:
    load_env()
    return [asyncio.run(_ping(m)) for m in models]


def main_connect_test(models: list[str], yes: bool = False) -> int:
    print(f"connect-test: {len(models)} call(s), one per model: {', '.join(models)}")
    print(f"  prompt: {PING!r}, at most 16 output tokens each (a fraction of a cent).")
    if not yes and input("  Make these calls? [y/N] ").strip().lower() != "y":
        print("  cancelled, no calls made")
        return 1
    results = connect_test(models)
    for r in results:
        print(f"  {'ok  ' if r['ok'] else 'FAIL'}  {r['model']:<40} {r['seconds']:>5}s  {r['detail']}")
    return 0 if all(r["ok"] for r in results) else 1
