# Task 2: Written answers

## 1. Debug it

**Failure.** My first build let Gemini run the ICD-10 tool and return schema-enforced JSON in one request, using automatic function calling. It called `icd10_lookup` nine times and returned no text, so `Draft.model_validate_json(response.text)` got `None` and failed with no clue why.

**Detect.** Log the tool calls per request and alert when a response ends on a function call instead of text. That points to the cause instead of a generic JSON error.

**Immediate fix.** My own loop, capped at four rounds, then a separate call with no tools that must produce the JSON. It is validated with Pydantic, gets one repair attempt, and otherwise returns a safe `status: "error"`.

**Design flaw.** The model decided when the loop ended, so nothing bounded the time, the cost or the outcome. Now code owns the control flow. Hitting the cap is treated as uncertainty: the answer still passes every check and is flagged for review. Prompt v3, which asks for one batched lookup, stopped it hitting the cap at all.

## 2. RAG vs long-context vs fine-tuning

- **RAG for rules and evidence.** Coding rules change yearly: V28 dropped about 2,000 codes from payment HCCs. Retrieved rules are updated by swapping documents, and citations give auditors the exact sentence. Retrieval also beats fine-tuning for injecting facts (Ovadia et al., 2024).
- **Long context for the encounter being coded.** MEAT depends on the whole note, and chunking can separate "history of" from the assessment. It is costly, so I would use it selectively: retrieval by default, the full encounter when the retrieved chunks aren't enough (Self-Route, Li et al., 2024).
- **Fine-tuning for the skill, later.** It teaches a task well (spotting rule-out and history-only conditions), but it needs thousands of coder-confirmed examples, which the Task 1 review queue produces.
- **What shifts this.** At high volume, a small fine-tuned model behind RAG beats long context on every chart. With a higher accuracy bar, I would add a long-context second pass on flagged charts. Rules stay in retrieval either way.

## 3. Cost and latency

**Assumptions:**
- 50,000 charts a month.
- About 2,000 tokens of context each.
- Gemini 3.8 Flash at $0.75 per million input tokens and $3.75 per million output tokens.
- One tool call means two model turns.

**Per chart:** about 5,600 input and 750 output tokens, close to what I measured in Task 1.

**Monthly cost:**
- Input: 280M tokens × $0.75/M ≈ $210.
- Output: 37.5M tokens × $3.75/M ≈ $140.
- Total: **about $350, or $0.007 a chart.**

**Latency:** 4–6 s per chart. A few workers clear the roughly 1,700 charts a day in under an hour.

**Biggest lever: the Batch API.** Retrospective review is a backlog, so batch pricing halves the cost to about $175 with the same model and prompt, so accuracy is unchanged. Next: thinking "low" cut output tokens by 56% in Task 1 with all eval cases still passing.

## 4. Failure-mode audit

The Task 1 workflow:
1. Scope check.
2. Hybrid retrieval of notes, then rules.
3. Sufficiency check.
4. Capped tool loop.
5. Validated JSON.
6. Checks on codes and claims.

| Failure | Control |
|---|---|
| Retrieval misses a rule and the model states it from memory (seen in my v1 eval) | Rules searched with the note's own text; the prompt forbids rules from memory; a whole-answer grounding check catches uncited sentences |
| Invented code, or a tool loop that never ends | Codes must come from the lookup or they are removed and flagged; the loop is capped and hitting the cap flags the answer |
| Dependency down (rate limit, outage, judge) | Retry only on 429/5xx; an unavailable scope check fails closed; an unchecked claim is marked unverified and flagged |

## 5. Evaluating correctness and hallucination

- **Exact checks on every output, in CI:**
  - The code is valid and came from the lookup.
  - The cited sentence exists in the chart.
  - Every suggested HCC has a MEAT statement.
- **Judgment against a coder gold set:**
  - Two coders label independently and a senior coder adjudicates.
  - Their agreement rate is the ceiling for the model.
  - Scoring is at both the ICD-10 code level and the HCC level, with a per-case rubric for the evidence.
- **Hallucination rate:** the share of suggested codes whose evidence a coder rejects. It is tracked separately from missed codes, because over-coding is a compliance risk and missing codes is lost revenue.
  - An LLM judge can scale this only after it agrees with coders and with itself.
  - My first judge gave three verdicts on one question across six runs.
- **In production:** every coder accept, edit or reject is a label. Override rate per HCC shows weak spots, which join the regression set.

## 6. Deployment call

**As-is with real data: no.** It is tested on eight synthetic cases, has no access control and has no HIPAA BAA. First I would need:
- BAAs with every vendor (Gemini via Vertex AI; Jev, or a self-hosted judge).
- Validation on a few hundred coder-labelled charts.
- SSO with roles.
- An audit log.

**Tomorrow:** an internal pilot on de-identified data.
- **Hosting:** FastAPI in a container on Cloud Run inside the VPC, behind SSO, with keys in Secret Manager.
- **Logging:** request id, prompt and index version, chunk ids, codes, flags, latency and tokens, never chart text.
- **Monitoring:** dashboards on flag rate, codes removed and judge failures.
- **Gate:** the eval runs in CI and blocks regressions.
- **Rollback:** redeploy the previous image, which carries its prompt and index versions.

The first real-data step is **shadow mode**: suggestions are recorded but not shown, and compared with coders' final codes.
