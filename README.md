# Grounded Coding Assistant

A small service that answers medical-coding questions **only from a corpus of clinical notes and coding rules**, with citations to the exact chunk, ICD-10 codes that come from a lookup tool, and a JSON response validated against a schema. When the documents don't support an answer, it says so instead of guessing, and it flags anything a certified coder needs to check.

Built for the RAAPID Applied AI Engineer take-home. All documents are synthetic; there is no real patient data.

## How it works

```
question
  → scope check (judge)              treatment advice or unrelated → out_of_scope
  → retrieve patient notes           BM25 + embeddings, merged with Reciprocal Rank Fusion
  → retrieve rules                   searched with the question + the notes' own text
  → answerable from these chunks?    judge; "not" → insufficient_evidence
  → answer model + icd10_lookup      our own tool loop, capped at 4 rounds
  → structured JSON                  Pydantic schema + business rules, one repair retry
  → checks                           codes must come from the tool; each claim and the
                                     whole answer checked against the chunks (judge)
  → response with review flags
```

Every design decision, the options considered and why, is in [DECISIONS.md](DECISIONS.md).

## Run it

Requires Python 3.11+ and a Gemini API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GEMINI_API_KEY (and JEV_API_KEY if you have one)

python ask.py build             # chunk, add context lines, embed: once
python ask.py "Can COPD be coded for Patient D?"
python run_evals.py             # the 8-question eval, scored by code
streamlit run app.py            # demo interface
uvicorn api:app --port 8000     # HTTP endpoint: POST /answer {"question": "..."}
```

The judge uses Jev when `JEV_API_KEY` is set, and otherwise sends the same typed questions to Gemini (`gemini-3.8-flash`, low thinking).

## Evaluation

Eight questions, each built around one coding trap (over-coding, "history of", "rule out", past history only, a fact not in the corpus, treatment advice). A case passes only if status, citations, expected codes, forbidden codes and grounding all hold.

| Prompt | Passed | Avg time | Change |
|---|---|---|---|
| v1 | 7/8 | 14.7 s | one-sentence prompt; Q4 stated the rule-out rule from memory and skipped the symptom code |
| v2 | 8/8 | 23.1 s | grounding and code rules, two-step retrieval, whole-answer check |
| v3 | 8/8, twice in a row | 18.4 s | v2 + one batched lookup per round, thinking level "low"; judge moved from flash-lite to 3.8-flash after flash-lite gave different answers on repeated runs |

## Layout

```
data/docs/        synthetic notes (N1–N5) and rules (P1–P3)
data/icd10.json   the lookup tool's code table
evals/            eval set and saved results per prompt version
prompts/          system prompt versions
raapid/           chunking, index, retrieval, judge, ICD-10 tool, schema, pipeline
ask.py            command line
api.py            FastAPI endpoint
run_evals.py      eval runner
app.py            Streamlit demo (includes switches to simulate a truncated JSON reply and a judge outage)
NOTE.md           architecture note
DECISIONS.md      design decisions, options considered, and why
TASK2_ANSWERS.md  Task 2 written answers
```
