"""Unified LLM wrapper for Google AI Studio (Gemini), Groq, and OpenRouter.

Every call attempt (including failed/retried calls) is appended to
artifacts/llm_call_log.jsonl so you can track call budgets accurately.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Optional

from src.config import (
    ARTIFACTS_DIR,
    CALL_LOG_PATH,
    MODEL_NAME,
    PROVIDER,
    TEMPERATURE,
    TIER_CALL_CAPS,
)


def get_call_count(provider: Optional[str] = None) -> int:
    """Return total logged call attempts (optionally filtered by provider)."""
    if not CALL_LOG_PATH.exists():
        return 0
    count = 0
    with CALL_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if provider is None:
                count += 1
            else:
                try:
                    entry = json.loads(line)
                    if entry.get("provider") == provider:
                        count += 1
                except json.JSONDecodeError:
                    count += 1
    return count


def _append_call_log(entry: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with CALL_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _call_gemini(prompt: str, system_prompt: Optional[str], model: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env before calling Gemini.")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_prompt if system_prompt else None,
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()


def _call_groq(prompt: str, system_prompt: Optional[str], model: str, temperature: float) -> str:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env before calling Groq.")

    client = Groq(api_key=api_key)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def _call_openrouter(prompt: str, system_prompt: Optional[str], model: str, temperature: float) -> str:
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to .env before calling OpenRouter.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def llm_call(
    prompt: str,
    system_prompt: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = TEMPERATURE,
    tag: str = "general",
    max_cap_tier: Optional[str] = None,
    sleep_seconds: float = 0.0,
) -> str:
    """Invoke the configured LLM provider and log the attempt to llm_call_log.jsonl.

    Raises RuntimeError if max_cap_tier (e.g. 'C', 'B', 'A') would be exceeded.
    """
    active_provider = (provider or PROVIDER).strip().lower()
    active_model = (model or MODEL_NAME).strip()

    if max_cap_tier is not None:
        cap = TIER_CALL_CAPS[max_cap_tier.upper()]
        used_provider = get_call_count(provider=active_provider)
        if used_provider >= cap:
            raise RuntimeError(
                f"Call budget reached on {active_provider} ({used_provider}/{cap} for Tier {max_cap_tier.upper()}). "
                "Stop calling or switch provider."
            )

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    started = time.perf_counter()
    status = "ok"
    error_msg = None
    response_text = ""

    try:
        if active_provider == "gemini":
            response_text = _call_gemini(prompt, system_prompt, active_model, temperature)
        elif active_provider == "groq":
            response_text = _call_groq(prompt, system_prompt, active_model, temperature)
        elif active_provider == "openrouter":
            response_text = _call_openrouter(prompt, system_prompt, active_model, temperature)
        else:
            raise ValueError(
                f"Unsupported provider '{active_provider}'. Use 'gemini', 'groq', or 'openrouter'."
            )
    except Exception as exc:
        status = "error"
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        _append_call_log(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "tag": tag,
                "provider": active_provider,
                "model": active_model,
                "status": status,
                "elapsed_ms": elapsed_ms,
                "error": error_msg,
            }
        )

    return response_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect LLM call budget or run a 1-call smoke test.")
    parser.add_argument("--smoke-test", action="store_true", help="Send 1 complaint from halden_sample.csv.")
    args = parser.parse_args()

    print(f"Configured provider={PROVIDER}, model={MODEL_NAME}")
    print(f"Total logged calls so far: {get_call_count()}")

    if args.smoke_test:
        import pandas as pd
        from src.config import DESKS, HALDEN_SAMPLE_CSV

        df = pd.read_csv(HALDEN_SAMPLE_CSV, nrows=1)
        narrative = str(df.iloc[0]["narrative"])[:500]
        prompt = (
            "Classify this complaint into exactly one of these 8 desks: "
            + ", ".join(DESKS)
            + f".\n\nComplaint:\n{narrative}\n\nDesk:"
        )
        reply = llm_call(prompt, tag="smoke_test")
        print("Smoke test reply:", reply)
        print("Total logged calls now:", get_call_count())


if __name__ == "__main__":
    main()
