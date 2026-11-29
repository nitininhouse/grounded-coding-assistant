"""Run the eval set and score every case by code, not by opinion.

    python run_evals.py            # uses PROMPT_VERSION from .env (default v2)
    PROMPT_VERSION=v1 python run_evals.py

A case passes only if all of these hold:
  status       the status matches the expected one
  citations    every must_cite document is cited by a verified claim
  codes        every expected code is suggested
  traps        no forbidden code is suggested
  grounded     no claim was removed, and the whole answer was judged supported by the chunks
"""
import json
import time
from pathlib import Path

from raapid.pipeline import Service

ROOT = Path(__file__).parent


def score(case: dict, resp) -> dict:
    cited_docs = {c.chunk_id.split("#")[0] for c in resp.citations if c.verified}
    suggested = {c.code for c in resp.suggested_codes}
    checks = {
        "status": resp.status == case["expected_status"],
        "citations": set(case["must_cite"]) <= cited_docs,
        "codes": set(case["expected_codes"]) <= suggested,
        "traps": not (set(case["forbidden_codes"]) & suggested),
        "grounded": not any(r.startswith(("claim removed", "the answer contains statements")) for r in resp.review_reasons),
    }
    return {"passed": all(checks.values()), "checks": checks}


def main() -> None:
    cases = json.loads((ROOT / "evals" / "eval_set.json").read_text())["cases"]
    service = Service()
    rows = []
    for case in cases:
        t = time.perf_counter()
        resp = service.answer(case["question"])
        result = score(case, resp)
        rows.append({
            "id": case["id"],
            "tests": case["tests"],
            **result,
            "status": resp.status,
            "suggested": sorted(c.code for c in resp.suggested_codes),
            "review_reasons": resp.review_reasons,
            "seconds": round(time.perf_counter() - t, 1),
            "usage": resp.meta.get("usage", {}),
            "answer": resp.answer,
        })
        failed = [k for k, ok in result["checks"].items() if not ok]
        print(f'{case["id"]}  {"PASS" if result["passed"] else "FAIL"}  {rows[-1]["seconds"]:>5}s  '
              f'status={resp.status:<22} codes={rows[-1]["suggested"]}  {"failed: " + ", ".join(failed) if failed else ""}')

    passed = sum(r["passed"] for r in rows)
    tokens_in = sum(u["input_tokens"] for r in rows for u in r["usage"].values())
    tokens_out = sum(u["output_tokens"] for r in rows for u in r["usage"].values())
    secs = [r["seconds"] for r in rows]
    print(f"\n{passed}/{len(rows)} passed | prompt {service.prompt_version} | "
          f"avg {sum(secs)/len(secs):.1f}s per question | tokens in {tokens_in}, out {tokens_out}")
    out = ROOT / "evals" / f"results_{service.prompt_version}.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
