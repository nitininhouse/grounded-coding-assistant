# Grounded Coding Assistant: architecture note

A coder asks about a patient's documentation ("Can COPD be coded for Patient D?"). The service answers only from a corpus of clinical notes and coding rules, cites the chunk behind each claim, takes ICD-10 codes only from a lookup tool, and returns schema-validated JSON. When the corpus doesn't support an answer it says so, and anything a coder should check is flagged with the reason. The corpus is eight synthetic documents: five patient notes, each built around a coding trap (over-coding, "history of", "rule out", past history only), and three rule documents paraphrasing real guidance (ICD-10-CM Guidelines IV.H and I.C.2.d, the MEAT standard, payer policies).

## Architecture

```
question → scope check → retrieve notes → retrieve rules (with the notes' text)
         → answerable? → answer model + icd10_lookup loop → structured JSON
         → codes from tool only → claims and whole answer checked → response + flags
```

- **Chunking:** at section headings, because the section decides the meaning: "depression" under Past Medical History is not codeable, under Assessment and Plan it may be. Sections over ~300 tokens split into overlapping windows, which is also the plan for charts beyond the context window. Each chunk carries a code-written label (document, patient, visit, section) and an LLM-written context line (Anthropic's contextual retrieval), used for search only.
- **Retrieval:** BM25 plus embeddings, merged with Reciprocal Rank Fusion, since coding mixes meaning with exact terms ("rule out", "E11.22"). Notes are retrieved for the question, then rules for the question plus the notes' text: the note says "rule out COPD", the question doesn't.
- **Judge:** typed questions (Jev, or Gemini 3.8 Flash when no Jev key is set) decide scope, whether the chunks can answer, and whether each claim is supported.
- **Tool loop:** a real function call in my own loop, capped at four rounds, after Gemini's automatic function calling looped nine times without answering. Lookups are batched into one call.
- **Structured output:** Gemini structured output into a Pydantic schema plus business rules (an answer needs a citation; a refusal can't carry codes); one repair attempt, then a safe `error` response.

## Prompt and reasoning design

v1, one sentence, passed 7 of 8: on the COPD question it stated the rule-out rule from memory, uncited, and skipped the symptom code. v2 added grounding rules (nothing from memory, every statement cited), code rules (codes only from the tool; suggest the symptom or history code when a diagnosis can't be coded; list tempting unsupported codes with reasons) and one citation per claim. With two-step retrieval and a whole-answer check it passed 8 of 8, at 23 s a question. v3 batches lookups into one call with thinking set to "low": 56% fewer output tokens, still 8 of 8.

## Grounding and guardrails

- **Refuse before generating:** treatment-advice questions stop before retrieval. If the judge finds the chunks lack the answer, the service returns `insufficient_evidence` without calling the answer model. A similarity threshold can't do this: "Patient A's member ID" matches Patient A's note well while the ID isn't in it.
- **Check after generating:** codes the tool didn't return are removed and flagged; each claim is checked against its chunk, and the whole answer against all retrieved chunks, which catches sentences that cite nothing.
- **Review signal:** `review_reasons` and `missing_information` a coder can act on ("spirometry pending"), rather than a self-reported confidence number.
- **Human in the loop:** flagged answers go to a coder first, and `requires_coder_confirmation` means no code enters a chart or payer submission until a certified coder confirms it. Lookup-grounded coding still leaves about 1% invalid codes in published work, and a wrong submitted code bills for a condition the patient doesn't have.
- **Failures:** retries on rate limits and server errors only; an unavailable scope check fails closed; an unchecked claim is flagged. The demo simulates a truncated JSON reply and a judge outage.

## Evaluation

Eight cases scored by code on five checks: status, citations, expected codes, forbidden (trap) codes, grounding. No trap code was ever suggested.

| Prompt | Passed | Avg time |
|---|---|---|
| v1 | 7/8 | 14.7 s |
| v2 | 8/8 | 23.1 s |
| v3 | 8/8, in two consecutive runs | 18.4 s |

Re-running the eval caught a flaky judge: flash-lite gave the same question three different verdicts in six runs, once refusing a question it should answer. Gemini 3.8 Flash with clearer wording gave the correct verdict in 28 of 28 runs, at the cost of about 4 s per question.

## Cost, latency and scale

About 4,900 input and 800 output tokens per question across the answer model and judge: under a cent at listed Gemini 3.8 Flash prices. Latency averages 18 s, mostly the answer model's turns. At thousands of documents a day, indexing is one context-line call and one embedding per chunk, done once; retrospective review can run on the Batch API at half price; the in-memory index moves to a vector database filtered per patient.

## Known limitations

- Eight synthetic cases is a smoke test, not evidence of accuracy; each case needs more repeated runs (pass^k).
- No Jev key was available, so the judge was the same model family it checks, which can share blind spots.
- Similarity and support thresholds are untuned starting values.
- Claim checks rely on the judge alone; an exact-match quote check in code is the first addition.
- 16 ICD-10 codes, not the full set or V28 HCC mapping; 18 s is too slow for interactive use.

## Productionizing inside RAAPID

- **PHI:** BAAs with every vendor that sees chart text (Gemini via Vertex AI; Jev or a self-hosted judge); de-identify where the task allows; encrypt in transit and at rest; log ids, codes, flags and latency, never chart text; SSO, roles and an audit log.
- **Rollout:** shadow mode on live charts first, with suggestions recorded but not shown, compared against coders' final codes.
- **Feedback loop:** coder accepts, edits and rejects are labels; override rate per HCC shows weak spots, and those cases join a regression set that gates every prompt, model or index change in CI.
