"""Typed judgement questions (decisions 3, 4 and 7), answered by Jev.

Jev (TypeSafe) takes a `state` and typed questions and returns typed answers with
probabilities: `choice` picks one option from a fixed set, `noul` returns 0 to 1.
Without a JEV_API_KEY the same questions go to a Gemini model (JUDGE_MODEL) through a
structured-output schema, so the pipeline runs either way and only the judge changes.
"""
from typing import Literal

import httpx
from pydantic import create_model

from .config import JEV_API_KEY, JUDGE_MODEL
from .llm import Usage, client
from google.genai import types

JEV_URL = "https://api.typesafe.ai/v1/systemone"


class JudgeError(RuntimeError):
    pass


# Set by the demo to show how the pipeline behaves when the judge is down.
simulate_outage = False


def ask(state: str, questions: dict, usage: Usage | None = None) -> dict:
    """questions: {name: {"type": "choice", "instructions": ..., "criteria": {option: meaning}}
                   or {"type": "noul", "instructions": ...}}
    returns:      {name: {"choice": option, "probabilities": {...}} or {"noul": float}}"""
    if simulate_outage:
        raise JudgeError("judge unavailable (simulated outage)")
    if JEV_API_KEY:
        return _ask_jev(state, questions)
    return _ask_gemini(state, questions, usage)


def judge_name() -> str:
    return "jev" if JEV_API_KEY else f"gemini-fallback ({JUDGE_MODEL})"


def _ask_jev(state: str, questions: dict) -> dict:
    try:
        r = httpx.post(
            JEV_URL,
            headers={"Authorization": f"Bearer {JEV_API_KEY}"},
            json={"model": "jev-latest", "state": state, "questions": questions},
            timeout=15,
        )
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise JudgeError(f"Jev request failed: {e}") from e
    out = {}
    for name, a in r.json()["answers"].items():
        out[name] = {"choice": a["choice"], "probabilities": a.get("probabilities", {})} if a["type"] == "choice" else {"noul": a["noul"]}
    return out


def _ask_gemini(state: str, questions: dict, usage: Usage | None) -> dict:
    fields, lines = {}, []
    for name, q in questions.items():
        if q["type"] == "choice":
            options = tuple(q["criteria"])
            fields[name] = (Literal[options], ...)
            meanings = "; ".join(f'"{k}" = {v}' for k, v in q["criteria"].items())
            lines.append(f"- {name}: {q['instructions']}. Choose one of: {meanings}.")
        else:
            fields[name] = (float, ...)
            lines.append(f"- {name}: a probability from 0 to 1 that this is true: {q['instructions']}.")
    schema = create_model("Judgement", **fields)
    prompt = f"{state}\n\nAnswer each question about the text above, judging only from the text:\n" + "\n".join(lines)
    try:
        r = client.models.generate_content(
            model=JUDGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=schema, temperature=0,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
            ),
        )
        parsed = schema.model_validate_json(r.text)
    except Exception as e:  # network, rate limit or an unparseable judgement
        raise JudgeError(f"fallback judge failed: {e}") from e
    if usage:
        usage.add(JUDGE_MODEL, r)
    out = {}
    for name, q in questions.items():
        value = getattr(parsed, name)
        out[name] = {"choice": value, "probabilities": {value: 1.0}} if q["type"] == "choice" else {"noul": max(0.0, min(1.0, value))}
    return out
