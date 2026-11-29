# Task 2: Written answers

## 1. Debug it

**What happened.** Before writing the pipeline, I tested whether Gemini could run the ICD-10 tool and return schema-enforced JSON in a single request, using the SDK's automatic function calling. It accepted the configuration, then called `icd10_lookup` nine times in a row and returned no text at all. A parser written the obvious way, `Draft.model_validate_json(response.text)`, would have received `None` and failed, and the same thing would happen in production any time the model looped, with no clue why.

**How I'd detect it.** The symptom is an empty or unparseable final response, so the first signal is a parse failure. But the cause is visible before that: the response ends on a function call instead of text, and the call count keeps climbing. Logging the number of tool calls per request and alerting on requests that end without text catches it directly, instead of surfacing as a generic JSON error.

**The immediate fix.** I replaced automatic function calling with my own loop, capped at four rounds (`MAX_TOOL_ROUNDS` in `raapid/config.py`). If the cap is hit, the loop stops and the answer is written from the lookups made so far. The final JSON comes from a separate call with no tools attached, so the model has to produce an answer rather than another tool call. That output is then validated with Pydantic, and a failure gets one repair attempt before the service returns a safe `status: "error"` response.

**The underlying design flaw.** The real mistake was letting the model decide when the loop ends. A model can always choose one more call, and nothing in that design bounded the time, the cost or the outcome. Now code owns the control flow and the model only decides what to look up inside it. Hitting the cap is treated as uncertainty, not failure: the answer still passes every check (codes the tool never returned are removed, and each claim is verified against its source), and it is flagged `needs_human_review` with the reason, so a coder knows it may be incomplete. In the eval this happened once, on the COPD question with prompt v2: the answer was correct but flagged. Prompt v3, which asks for all lookups in one batched call, stopped it hitting the cap at all.

## 2. RAG vs long-context vs fine-tuning for HCC coding

They solve different parts of the problem, so I'd use them for different jobs rather than pick one.

**RAG for the rules and the evidence.** Coding rules change every year: V28, fully phased in for 2026, dropped roughly 2,000 diagnosis codes from payment HCCs. Rules held in a retrieved corpus are updated by replacing documents; rules trained into weights go stale and need retraining. RAG also gives an auditor what they need, a citation to the exact sentence in the chart. And it is the more reliable way to give a model knowledge: Ovadia et al. (EMNLP 2024) found retrieval beat fine-tuning for both familiar and new facts, and fine-tuning risked forgetting. This is what I built in Task 1.

**Long context for the note being coded.** Whether a condition meets MEAT depends on the whole encounter, and splitting a note can separate "history of" from the assessment. Long-context models understand long documents better than RAG, but cost much more (Li et al., 2024). So I'd use it selectively: the full text of the one encounter being judged, not a patient's whole year of charts for every query. Their Self-Route idea fits: retrieval by default, the full document when the model reports the retrieved pieces aren't enough.

**Fine-tuning for the skill, later.** Fine-tuning is weak at teaching facts but strong at teaching a task: published ICD-coding studies report large gains (one from 29.7% to 62.6% with about 100 notes per code). The skill here is reading documentation like a coder: spotting rule-out, history-only and unaddressed conditions. That needs thousands of coder-confirmed examples, which the review workflow in Task 1 produces as a by-product.

**What changes the recommendation.** At higher volume, cost dominates, so a smaller fine-tuned model behind RAG beats sending long context on every chart. If the accuracy bar rises, I'd add a long-context second pass on every flagged encounter and fine-tune on coder corrections, while keeping rules in retrieval regardless, because they change every year.

## 3. Cost and latency estimate

**Assumptions.** 50,000 chart summaries a month, about 2,000 tokens of context each, one LLM call plus one tool call per document, on Gemini 3.8 Flash at $0.75 per million input tokens and $3.75 per million output tokens (third-party listings, November 2026; to be confirmed against Google's pricing page). One tool call means two model turns: the turn that requests the tool, and the turn that answers with its result.

**Tokens per document.** Turn 1: about 2,600 input (context plus prompt and schema) and 150 output. Turn 2: about 3,000 input (the same plus the tool result) and 600 output, including thinking at the "low" level. Roughly 5,600 input and 750 output in total, which is close to what I measured in Task 1 (about 4,200 input and 1,000 output per answered question over three calls).

**Monthly cost.** 280M input tokens × $0.75/M ≈ $210, plus 37.5M output tokens × $3.75/M ≈ $140, so about **$350 a month, or $0.007 per chart**. My Task 1 checks add judge calls, about 2,000 input tokens per chart on the same model, roughly $90 more.

**Latency.** About 4 to 6 seconds per chart for the two turns, based on my per-step timings. At 50,000 a month (around 1,700 a day) throughput is not the constraint; a handful of concurrent workers clears a day's volume in under an hour.

**Highest-leverage change: the Batch API.** Retrospective chart review is a backlog, not a live conversation, so nobody waits on a single chart. Batch processing is half price, which cuts about $350 to about $175 a month with no change to the model, prompt or output, so accuracy is untouched. The next lever is the one I measured in Task 1: dropping thinking from the default to "low" cut output tokens by 56% with all eight eval cases still passing.

## 4. Failure-mode audit

The Task 1 workflow: a scope check, hybrid retrieval of notes then rules, a sufficiency check, the answer model with an `icd10_lookup` tool loop, a validated JSON answer, and checks on codes and claims. Three failures I either hit or designed against:

**The retrieval misses the rule, and the model fills the gap from memory.** In my v1 eval run, the COPD question retrieved the note ("rule out COPD") but not the uncertain-diagnosis guideline, and the model stated the rule anyway, uncited. *Controls:* rules are now retrieved with the note's own text (the note says "rule out", the question doesn't), the prompt forbids rules from memory, and a judge checks the whole answer against the retrieved chunks, so uncited sentences can't slip past the per-claim check.

**The model invents a code, or never stops calling the tool.** *Controls:* every code in the output must have been returned by a lookup in that request, or it is removed and flagged; the tool loop is capped at four rounds, and hitting the cap flags the answer for review.

**A dependency fails: rate limits, a Gemini outage, the judge being unavailable.** *Controls:* retries with backoff only on 429 and 5xx (a bad request is never retried); if the scope check can't run, the request fails closed with `status: "error"` instead of answering unchecked; if a claim can't be checked, it is marked unverified and flagged rather than silently trusted.

## 5. Evaluating correctness when "correct" needs clinical judgment

I'd separate what can be checked exactly from what needs a coder, and measure each differently.

**Exact checks, on every output:** the code is valid and came from the lookup; the cited sentence exists in the chart; required elements are present (a MEAT-supporting statement for every suggested HCC). These are cheap and run in CI.

**Judgment, against coder-built gold sets.** Two certified coders code the same sample independently, and a senior coder adjudicates disagreements. Their agreement rate sets the ceiling: the model isn't penalised for disagreeing where coders themselves disagree. I'd score at two levels, exact ICD-10 code and HCC category, since payment depends on the HCC, and grade the evidence with a per-case rubric (OpenAI's HealthBench does the same, with physician-written rubrics per conversation).

**Hallucination rate** is the share of suggested codes whose evidence a coder rejects as unsupported. It's tracked separately from missed codes, because over-coding is a compliance risk and missed codes are lost revenue; they aren't equally bad. An LLM judge can scale this, but only after its labels agree with coders on a held-out set, and with itself: in Task 1, my first judge model gave three different verdicts on the same question across six runs, which I only caught by re-running the eval.

**In production,** every coder accept, edit or reject in the review queue is a free label. Override rate per HCC shows where the model is weakest, and those cases join the regression set.

## 6. Deployment call

**Deploying it as-is to real users with real data: no.** It has only been tested on eight synthetic questions, it has no access control, and its vendors haven't signed a HIPAA Business Associate Agreement. Before any PHI touches it I'd want: BAAs with every vendor that sees chart text (Gemini through Vertex AI under Google's BAA, and Jev under its own or replaced by a self-hosted judge); validation on a few hundred coder-labelled real charts; SSO with role-based access; and an audit log of who asked what and what the system returned.

**What I'd deploy tomorrow** is an internal pilot on synthetic or de-identified data. The FastAPI service goes in a container on Cloud Run inside RAAPID's VPC, behind SSO, with keys in Secret Manager. Every request logs a request id, prompt version, index version, retrieved chunk ids, codes, review reasons, latency and tokens, but no chart text. Dashboards track the review-flag rate, codes removed by the tool check, judge failures and latency. The eight-case eval runs in CI and blocks any prompt or index change that drops a case. **Rollback** is redeploying the previous image, because prompt and index versions ship with it.

The first real-data step would be shadow mode: the service runs alongside coders on live charts, its suggestions are recorded but not shown, and they're compared with what coders actually code before anyone relies on it.
