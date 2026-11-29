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
