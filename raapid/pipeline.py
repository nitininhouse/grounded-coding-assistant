"""One question in, one validated JSON response out.

    scope check (judge) -> retrieve -> enough evidence? (score, then judge)
    -> answering model with icd10_lookup tool loop -> final structured answer
    -> validate, repair once -> codes must come from the tool -> claims checked by judge

The answering model sits in the middle; code and the judge check before and after it.
"""
import time
from concurrent.futures import ThreadPoolExecutor

from google.genai import types
from pydantic import ValidationError

from . import judge
from .config import ANSWER_MODEL, ANSWER_THINKING, MAX_TOOL_ROUNDS, MIN_SIMILARITY, MIN_SUPPORT, PROMPT_VERSION, PROMPTS_DIR
from .icd10 import DECLARATION, ICD10Lookup
from .index import Index
from .llm import Usage, generate
from .retrieve import search
from .schema import Citation, Code, Draft, Response, rule_errors

CODER_REVIEW = "Codes are suggestions: a certified coder must confirm each one before it enters a chart or a payer submission."

SCOPE_QUESTION = {
    "scope": {
        "type": "choice",
        "instructions": "What kind of request is the QUESTION",
        "criteria": {
            "in_scope": "asks about what the patients' records document, diagnosis coding, or coding and payer documentation policy",
            "treatment_advice": "asks what treatment, medication, test or clinical management a patient should receive",
            "other": "unrelated to patient records, coding or coding policy",
        },
    }
}

SUFFICIENCY_QUESTION = {
    "answerable": {
        "type": "choice",
        "instructions": (
            "Do the CHUNKS contain the documentation needed to answer the QUESTION? ICD-10 codes do not need "
            "to appear in the chunks: codes come from a separate lookup tool, so judge only whether the "
            "documentation and rules needed are present. An answer of 'no' or 'not supported' counts as "
            "answerable when the chunks contain the facts that show it"
        ),
        "criteria": {
            "fully": "the chunks contain everything needed to answer",
            "partially": "the chunks contain part of what is needed",
            "not": "the chunks do not contain the information asked for",
        },
    }
}


class Service:
    def __init__(self, prompt_version: str = PROMPT_VERSION) -> None:
        self.index = Index()
        self.lookup = ICD10Lookup()
        self.prompt_version = prompt_version
        self.system = (PROMPTS_DIR / f"system_{prompt_version}.md").read_text()
        self.simulate_truncated_json = False  # set by the demo to show the repair path

    def answer(self, question: str) -> Response:
        t0 = time.perf_counter()
        usage = Usage()
        meta = {"prompt_version": self.prompt_version, "judge": judge.judge_name(), "timings_ms": {}}

        def finish(resp: Response) -> Response:
            meta["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000)
            meta["usage"] = usage.calls
            resp.meta = meta
            resp.needs_human_review = bool(resp.review_reasons)
            return resp

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            meta["timings_ms"][name] = round((now - since) * 1000)
            return now

        # 1. Scope (decision 4). If the judge is down we cannot confirm scope: fail closed.
        t = time.perf_counter()
        try:
            scope = judge.ask(f"QUESTION: {question}", SCOPE_QUESTION, usage)["scope"]["choice"]
        except judge.JudgeError as e:
            return finish(Response(status="error", answer="The scope check is unavailable, so the question was not processed.", review_reasons=[str(e)]))
        t = lap("scope", t)
        if scope != "in_scope":
            return finish(Response(
                status="out_of_scope",
                answer="This service supports coding and documentation review. It does not give treatment or clinical management advice."
                if scope == "treatment_advice" else "This question is outside coding and documentation review.",
            ))

        # 2. Retrieve (decision 2), then a minimum similarity (decision 3).
        hits = search(self.index, question)
        t = lap("retrieve", t)
        meta["retrieved"] = [{"chunk_id": h.chunk_id, "similarity": round(h.similarity, 3)} for h in hits]
        best = max((h.similarity for h in hits), default=0.0)
        if best < MIN_SIMILARITY:
            return finish(Response(
                status="insufficient_evidence",
                answer="No document in the corpus is relevant to this question.",
                missing_information=["no relevant documentation found"],
            ))
        chunks = [self.index.by_id[h.chunk_id] for h in hits]
        chunk_block = "\n\n".join(f"[{c.chunk_id}] ({c.label})\n{c.text}" for c in chunks)

        # 3. Is the answer in these chunks at all? (decision 3)
        review = []
        try:
            answerable = judge.ask(f"QUESTION: {question}\n\nCHUNKS:\n{chunk_block}", SUFFICIENCY_QUESTION, usage)["answerable"]["choice"]
        except judge.JudgeError as e:
            answerable = "unknown"
            review.append(f"sufficiency check unavailable ({e})")
        t = lap("sufficiency", t)
        meta["answerable"] = answerable
        if answerable == "not":
            return finish(Response(
                status="insufficient_evidence",
                answer="The documents do not contain the information needed to answer this question.",
                missing_information=[f"information asked for in: {question}"],
            ))
        if answerable == "partially":
            review.append("the retrieved documents only partly cover this question")

        # 4. Tool loop (decision 5): our own loop with a hard cap.
        contents = [types.Content(role="user", parts=[types.Part(text=f"QUESTION: {question}\n\nCHUNKS:\n{chunk_block}")])]
        tool_config = types.GenerateContentConfig(
            system_instruction=self.system,
            tools=[types.Tool(function_declarations=[DECLARATION])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=ANSWER_THINKING),
            temperature=0,
        )
        looked_up: dict[str, dict] = {}
        meta["tool_calls"] = []
        for _ in range(MAX_TOOL_ROUNDS):
            r = generate(ANSWER_MODEL, contents, tool_config, usage)
            calls = r.function_calls or []
            if not calls:
                break
            contents.append(r.candidates[0].content)  # keep the model's turn as-is (it carries thought signatures)
            replies = []
            for call in calls:
                conditions = [str(c) for c in (call.args or {}).get("conditions", [])][:10]
                try:
                    results = self.lookup(conditions) if conditions else {}
                    for found in results.values():
                        for c in found:
                            looked_up[c["code"]] = c
                    payload = {"results": results}
                except Exception as e:  # lookup failure goes back to the model, which can say codes are unavailable
                    payload = {"error": f"lookup failed: {e}"}
                meta["tool_calls"].append({"conditions": conditions, "returned": sorted({c["code"] for f in payload.get("results", {}).values() for c in f})})
                replies.append(types.Part.from_function_response(name=call.name, response=payload))
            contents.append(types.Content(role="user", parts=replies))
        else:
            review.append(f"the model was still calling tools after {MAX_TOOL_ROUNDS} rounds; answer written from the lookups so far")
        t = lap("tool_loop", t)

        # 5. Final structured answer, validated, with one repair (decision 6).
        final_config = types.GenerateContentConfig(
            system_instruction=self.system, response_mime_type="application/json", response_schema=Draft, temperature=0,
            thinking_config=types.ThinkingConfig(thinking_level=ANSWER_THINKING),
        )
        contents.append(types.Content(role="user", parts=[types.Part(text="Now give your final answer in the required JSON format.")]))
        draft, problems = None, []
        for attempt in range(2):
            r = generate(ANSWER_MODEL, contents, final_config, usage)
            text = r.text or ""
            if attempt == 0 and self.simulate_truncated_json:
                text = text[: len(text) // 2]  # demo: a reply cut off mid-JSON
            try:
                draft = Draft.model_validate_json(text)
                problems = rule_errors(draft, {c.chunk_id for c in chunks})
            except ValidationError as e:
                draft, problems = None, [f"the JSON did not match the schema: {e.errors()[:3]}"]
            if not problems:
                break
            meta.setdefault("repairs", []).append(problems)
            if attempt == 0:
                contents.append(types.Content(role="model", parts=[types.Part(text=text)]))
                contents.append(types.Content(role="user", parts=[types.Part(text="Your answer has these problems:\n- " + "\n- ".join(problems) + "\nReturn the corrected JSON.")]))
        t = lap("answer", t)
        if problems:
            return finish(Response(status="error", answer="The model's answer failed validation twice.", review_reasons=["output failed validation after one repair: " + "; ".join(problems)]))
        if meta.get("repairs"):
            review.append("the first answer failed validation and was repaired")

        # 6. Every code must have come from the lookup tool (decision 5).
        def keep(codes):
            out = []
            for c in codes:
                if c.code in looked_up:
                    out.append(Code(code=c.code, description=looked_up[c.code]["description"], reason=c.reason))
                else:
                    review.append(f"code {c.code} was removed: it was not returned by icd10_lookup")
            return out

        suggested = keep(draft.suggested_codes)
        not_supported = keep(draft.not_supported_codes)

        # 7. Each claim checked against the original text of its cited chunk (decision 7), in parallel.
        def support(cite):
            chunk = self.index.by_id[cite.chunk_id]
            q = {"supported": {"type": "noul", "instructions": "The CHUNK supports the CLAIM"}}
            try:
                return judge.ask(f"CLAIM: {cite.claim}\n\nCHUNK [{chunk.chunk_id}]:\n{chunk.text}", q, usage)["supported"]["noul"]
            except judge.JudgeError:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            scores = list(pool.map(support, draft.citations))
        citations = []
        for cite, s in zip(draft.citations, scores):
            if s is None:
                review.append(f"support check unavailable for claim: {cite.claim}")
                citations.append(Citation(**cite.model_dump(), verified=False))
            elif s < MIN_SUPPORT:
                review.append(f"claim removed, not supported by {cite.chunk_id} (support {s:.2f}): {cite.claim}")
            else:
                citations.append(Citation(**cite.model_dump(), verified=True, support=round(s, 2)))
        if draft.status == "answered" and not any(c.verified for c in citations):
            review.append("no claim in the answer was verified against its source")

        # 8. The whole answer against all retrieved chunks. The per-claim check above
        # only sees sentences that cite something; a rule stated from the model's own
        # knowledge with no citation would pass it unseen (eval Q4, prompt v1).
        if draft.status == "answered":
            whole = {"grounded": {"type": "noul", "instructions": "Every statement in the ANSWER is supported by the CHUNKS"}}
            evidence = "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in chunks)
            try:
                g = judge.ask(f"ANSWER:\n{draft.answer}\n\nCHUNKS:\n{evidence}", whole, usage)["grounded"]["noul"]
                meta["answer_grounded"] = round(g, 2)
                if g < MIN_SUPPORT:
                    review.append(f"the answer contains statements not supported by the retrieved chunks (grounded {g:.2f})")
            except judge.JudgeError as e:
                review.append(f"whole-answer grounding check unavailable ({e})")
        lap("support_check", t)

        return finish(Response(
            status=draft.status,
            answer=draft.answer,
            citations=citations,
            suggested_codes=suggested,
            not_supported_codes=not_supported,
            missing_information=draft.missing_information,
            review_reasons=review,
            requires_coder_confirmation=bool(suggested),
        ))
