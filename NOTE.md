# Grounded Coding Assistant: architecture note

## What it does

A coder asks a question about a patient's documentation ("Can COPD be coded for Patient D?"). The service answers only from a corpus of clinical notes and coding rules, cites the chunk behind each claim, takes ICD-10 codes only from a lookup tool, and returns JSON validated against a schema. When the corpus doesn't support an answer it says so, and anything a coder should check is flagged with the reason. The corpus is eight synthetic documents: five patient notes, each built around a coding trap (over-coding, "history of", "rule out", a condition in past history only), and three rule documents paraphrasing real guidance (ICD-10-CM Official Guidelines IV.H on uncertain outpatient diagnoses and I.C.2.d on history of malignancy, the MEAT standard, and payer policies).

## Architecture

```
question → scope check → retrieve notes → retrieve rules (with the notes' text)
         → answerable? → answer model + icd10_lookup loop → structured JSON
         → codes from tool only → claims and whole answer checked → response + flags
```

- **Chunking:** split at section headings, because in clinical notes the section decides the meaning: "depression" under Past Medical History is not codeable, under Assessment and Plan it may be. A section over ~300 tokens is split again into overlapping windows, which is also the plan for documents beyond the context window: a 300-page chart becomes many chunks, and only the relevant ones reach the model. Each chunk carries a code-written label (document, patient, visit, section) and an LLM-written context line, Anthropic's contextual retrieval. The context line is used for search only; evidence is always the original text.
- **Retrieval:** BM25 plus embeddings, merged with Reciprocal Rank Fusion, since coding mixes meaning ("kidney disease") with exact terms embeddings handle poorly ("rule out", "E11.22"). Notes and rules are retrieved separately, in two steps: notes for the question, then rules for the question plus the notes' text. The eval showed why. The note says "rule out COPD"; the question doesn't, so the rule couldn't be found from the question alone.
- **Judge:** typed yes/no and multiple-choice questions (Jev, or Gemini 3.8 Flash at low thinking when no Jev key is set) decide scope, whether the chunks can answer the question, and whether each claim is supported. I started with flash-lite as the judge; re-running the eval showed it answering the same question differently (two "not", two "fully", two "partially" in six runs), which made the service refuse a question it should answer. 3.8 Flash, with clearer wording (codes come from the tool, so they needn't appear in the chunks), gave the same correct verdict in 28 of 28 runs.
- **Tool loop:** a real function call. My own loop, capped at four rounds, after Gemini's automatic function calling looped nine times without answering in testing. The model batches all its lookups into one call.
- **Structured output:** Gemini structured output in a Pydantic schema, then business rules (an answered response needs a citation; an unanswerable one can't carry codes). One repair attempt with the error message, then a safe `error` response.

## Prompt and reasoning design

v1 was one sentence. In the eval it passed 7 of 8: on the COPD question it stated the rule-out rule from its own knowledge, uncited, and never suggested the symptom code. v2 added explicit grounding rules (no rules or facts from memory; every statement cited), code rules (codes only from the tool; suggest the documented symptom or history code when a diagnosis can't be coded; list tempting unsupported codes with reasons), and one-citation-per-claim. Together with two-step retrieval and a whole-answer grounding check, that reached 8 of 8, but took 23 s per question. v3 asks for all lookups in one batched call, and thinking is set to "low": 14 s per question, 56% fewer output tokens, still 8 of 8.

## Grounding and guardrails

- **Refusals before generation:** out-of-scope questions (treatment advice) stop before retrieval. If the judge finds the chunks don't contain the answer, the service returns `insufficient_evidence` without calling the answer model, so there is nothing to guess. This covers the case a similarity threshold can't: "Patient A's member ID" matches Patient A's note well while the ID isn't in it.
- **Checks after generation:** a code not returned by the tool is removed and flagged. Each claim is checked against its cited chunk, and the whole answer against all retrieved chunks, which catches sentences that cite nothing.
- **Review signal:** instead of a self-reported confidence number, the response lists `review_reasons` and `missing_information`, things a coder can act on ("the spirometry result is pending"). `needs_human_review` is set whenever there's a reason.
- **Human in the loop:** flagged answers go to a coder first. Independently, `requires_coder_confirmation` is set whenever a code is suggested: no code enters a chart or a payer submission until a certified coder confirms it. Even lookup-grounded coding leaves around 1% invalid codes in published work, and a wrong submitted code means billing for a condition the patient doesn't have.
- **Failure handling:** retries with backoff on rate limits and server errors only; a scope check that can't run fails closed; a claim that can't be checked is marked unverified and flagged. The demo can simulate a truncated JSON reply and a judge outage.

## Evaluation

Eight cases, each scored by code on five checks: status, required citations, expected codes, forbidden (trap) codes, and grounding. Every trap code was avoided in every run.

| Prompt | Passed | Average time | Output tokens, all models, 8 cases |
|---|---|---|---|
| v1 | 7/8 | 14.7 s | 7,750 |
| v2 | 8/8 | 23.1 s | 14,106 |
| v3 | 8/8 (14.2 s with the flash-lite judge); 8/8 and 8/8 again after switching the judge | 18.4 s | ~6,350 |

v1 failed the COPD case twice: first with single-step retrieval (the rule-out rule stated from memory, uncited, and no symptom code), then, after two-step retrieval, with the rule correctly cited but still no symptom code. The saved v1 results are from the second run.

## Cost, latency and scale

Per question on v3: about 4,900 input and 800 output tokens across the answer model and the judge, under a cent at listed Gemini 3.8 Flash prices. Latency is about 18 seconds on average: roughly 12 in the answer model's turns and the rest in the judge's checks, which became slower but consistent when the judge moved to 3.8 Flash. At thousands of documents a day, indexing is one context-line call and one embedding per chunk, done once per document; retrospective review can run on the Batch API at half price; the in-memory index would move to a vector database with metadata filters per patient. Task 2 has the full estimate.

## Known limitations

- Eight synthetic cases is a smoke test, not evidence of accuracy. The final configuration passed all eight in two consecutive runs; I'd run each case more times (pass^k) before trusting it, since outputs vary between runs: the first judge model showed exactly that.
- No Jev key was available, so all runs used the Gemini fallback judge, the same model as the one it checks, which can share its blind spots.
- Thresholds (minimum similarity 0.55, minimum support 0.5) are reasonable starting values, not tuned. The similarity threshold never triggered in the eval; the judge did the work.
- Claim checking relies on the judge alone; an exact-match quote check in code would catch invented quotes with certainty and is the first thing I'd add.
- The ICD-10 table has 16 codes. The full code set (about 70,000) needs the same hybrid search over it, plus V28 HCC mapping.
- 18 seconds a question is too slow for interactive use; next steps are running the scope check alongside retrieval and merging the tool loop's last turn with the structured answer.

## Productionizing inside RAAPID

- **PHI:** BAAs with every vendor that sees chart text (Gemini through Vertex AI, and Jev or a self-hosted judge); de-identify before third-party calls where the task allows; encrypt at rest and in transit; never log chart text, only ids, codes, flags, latency and tokens; access through SSO with roles, and an audit log of every request.
- **Rollout:** shadow mode first, running alongside coders on live charts with suggestions recorded but not shown, then comparison against coders' final codes.
- **Feedback loop:** every coder accept, edit or reject is a label. Override rate per HCC shows where the model is weakest, and those cases join the regression set, which gates every prompt, model or index change in CI.
