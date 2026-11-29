# Design decisions

Each decision lists the options considered, the choice, and why.

## 1. Chunking
- **Options:** fixed size, recursive, by section heading, whole document.
- **Choice:** split by section heading; split any section over ~300 tokens recursively with small overlap. Each chunk carries a code-written label (doc, patient, date, section) plus an LLM-written context line (Anthropic's contextual retrieval).
- **Why:** in clinical notes the section decides the meaning — "depression" under Past Medical History is not codeable, under Assessment and Plan it may be. Section-aware chunking kept those apart and beat fixed-size recursive chunking on clinical QA (13% → 50% fully accurate answers, PMC12649634). The context line is used for search only; citations and quote checks use the original text, so a wrong context line cannot become evidence.

## 2. Retrieval
- **Options:** embeddings only, keywords (BM25) only, hybrid.
- **Choice:** hybrid — embeddings + BM25, merged with Reciprocal Rank Fusion, top 5.
- **Why:** questions mix meaning ("kidney problems" → "CKD") with exact terms that embeddings handle poorly (ICD-10 codes, "rule out", "eGFR 38"). RRF needs no tuning.

## 3. When the answer is not in the documents
- **Options:** let the LLM decide; a minimum retrieval score; both.
- **Choice:** both, with Jev as the sufficiency judge. A weak retrieval score stops early. Otherwise Jev answers "can the question be answered only from these chunks?" (fully / partially / not); "not" returns `insufficient_evidence` without calling the answering model. Code still verifies every quote afterwards.
- **Why:** a score alone cannot tell that "Patient A's member ID" matches Patient A's note while the ID is absent. A prompt rule only lowers the chance of guessing; stopping before generation removes it.
- **Trade-offs noted (Jev):** extra vendor (needs a fallback judge if Jev is down); real PHI would require a HIPAA BAA with every vendor that sees it; Jev is validated on this eval set before its scores are trusted.

## 4. Scope check
- **Options:** check the question first, before retrieval; or check scope together with sufficiency in one Jev call after retrieval.
- **Choice:** check first. Jev classifies the question as coding / treatment_advice / other; anything but coding returns `out_of_scope` before any retrieval or generation.
- **Why:** the cheapest and safest path. An out-of-scope question (for example, which drug to start) never reaches the answering model, so it cannot be answered from the model's general medical knowledge.

## 5. ICD-10 codes (tool calling)
- **Options:** code table in the prompt; a real `icd10_lookup` function call; the function call plus a code check afterwards. For the tool's own search: exact match, keyword, meaning, or hybrid.
- **Choice:** a real `icd10_lookup(condition)` function call in the model's tool loop; the model must choose codes only from what the tool returned; afterwards code removes and flags any code that no lookup in this run returned. The tool searches the code table with the same hybrid method as retrieval (BM25 + embeddings, RRF).
- **Why:** grounding codes in a lookup cut invalid ICD-10 codes from 9.91% to 1.10% and raised accuracy from 72% to 86% (Scientific Reports, 2026), and constraining the model to retrieved candidates improved valid codes in ED coding (medRxiv 2024). It did not reach zero, hence the after-check. Missed candidates cause most errors (61% in a German study), and hybrid search found more correct codes in the top 10 than either method alone across all 98,186 ICD-10-CM codes (73% vs 69% / 64%).

## 6. Structured output
- **Options:** ask for JSON in the prompt; the model's built-in structured output; built-in structured output plus our own validation and one repair retry.
- **Choice:** Gemini structured output with our schema, then Pydantic validation of shape and business rules (an answered response has at least one citation; insufficient_evidence and out_of_scope carry no codes; needs_human_review is true whenever review_reasons is non-empty). On failure, the validation error is sent back once for repair; a second failure returns a safe `status: "error"` response with `needs_human_review: true` (fail closed).
- **Why:** structured output guarantees shape, not sense, so validation still runs in code. One retry catches most slips; a second failure signals a deeper problem that belongs with a human, not more retries. About 20 lines with Pydantic, no extra library.
- **To verify while building:** Google documents Gemini 3 combining structured output with function calling; an older SDK issue reported they could not be combined. If unsupported on our model, run the tool loop first and make a final structured call.
- **Output fields:** status, answer, citations (chunk_id, quote, verified), suggested_codes, not_supported_codes, missing_information, needs_human_review, review_reasons (see decision 8; no numeric confidence).

## 7. Checking the answer against the documents
- **Options:** exact-match quote check in code; Jev judging whether each cited chunk supports each claim; both.
- **Choice:** Jev only. For each claim, Jev is asked whether the cited chunk supports it (probability returned). Claims below threshold are removed and the response is flagged for review. `citations[].verified` means Jev judged the chunk to support the claim.
- **Why:** one check covers both failure types — an invented quote and a real quote used for a wrong claim — with a single mechanism to build, explain and tune.
- **Trade-off accepted:** an exact-match check in code would catch invented quotes with certainty at no cost; with Jev only, that case relies on a model judgment. If evaluation shows invented quotes getting through, the exact-match check is the first thing to add.

## 8. Confidence signal
- **Options:** the model's self-reported confidence; a number computed from our checks; a list of concrete reasons instead of a number.
- **Choice:** a reason list. The response carries `missing_information` and `review_reasons` (for example "one claim not supported by its citation", "output needed a repair retry", "code suggested — coder must confirm"), and `needs_human_review` is true whenever there is a reason.
- **Why:** a coder can act on "the spirometry result is missing" or "this claim was not supported"; a bare 0.72 tells them nothing about what to check. Model self-reported confidence is poorly calibrated. The assignment asks for a confidence or a missing-information signal, so a reason list satisfies it.
- **Trade-off:** no single number to sort or threshold a queue by. If RAAPID wants triage at volume, a computed score (lowest of the check signals) can be added alongside the reasons.

## 9. Human in the loop
- **Options:** a human reviews everything; a human reviews only flagged answers; tiered by risk.
- **Choice:** flagged answers (any review_reasons) go to a certified coder first, at the top of the queue; clean answers are not held up inside the tool. One fixed gate stays: no code is added to a patient chart or sent in a payer submission until a certified coder confirms it.
- **Why:** keeps coders' time on the answers most likely to be wrong, while accepting that checks are not perfect — even lookup-grounded coding left about 1% invalid codes in published work, which at thousands of charts a day is too many to send unseen. A wrong submitted code means billing for a condition the patient does not have. It also matches the payer policy in the corpus (P3 section 3).

## 10. Stack
- **Choice:** Python, Pydantic, Gemini (`gemini-3.8-flash` to answer, `gemini-3.5-flash-lite` for context lines and the fallback judge, `gemini-embedding-001` for retrieval), NumPy and rank-bm25 for the in-memory index; a CLI, a FastAPI endpoint and a Streamlit demo over one shared pipeline.
- **Why:** Pydantic makes schema and rule validation short and readable; Gemini covers embeddings, function calling and structured output with one key.

## Changes made after evaluation
- **Two-step retrieval** (decision 2): notes and rules were first retrieved together, then separately, and finally rules were searched with the question plus the retrieved notes' text. The COPD case showed the rule a note needs ("rule out") is in the note, not the question.
- **Whole-answer grounding check** (decision 7): the per-claim check only sees sentences that cite something; v1 stated a coding rule with no citation. A judge now also checks the whole answer against all retrieved chunks.
- **Speed:** thinking level "low" and one batched lookup call per round (prompt v3) cut the average from 23.1 s to 14.2 s and output tokens by 56%, all cases still passing.
- **Submission gate as a separate field:** `requires_coder_confirmation` is set whenever codes are suggested, independent of `needs_human_review`, so clean answers are not held in the review queue but no code is submitted unconfirmed (decision 9).
