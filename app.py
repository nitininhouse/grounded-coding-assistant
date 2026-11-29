"""Demo interface.

    streamlit run app.py

Three tabs: ask a question and see every step the pipeline took; the evaluation
results per prompt version (and a button to rerun them); and the architecture.
"""
import json
from pathlib import Path

import streamlit as st

from raapid import judge
from raapid.config import ANSWER_MODEL, ANSWER_THINKING
from raapid.pipeline import Service

ROOT = Path(__file__).parent
CASES = json.loads((ROOT / "evals" / "eval_set.json").read_text())["cases"]
STATUS_STYLE = {
    "answered": ("✅", "green"),
    "insufficient_evidence": ("⛔", "orange"),
    "out_of_scope": ("🚫", "orange"),
    "error": ("❗", "red"),
}

st.set_page_config(page_title="Grounded Coding Assistant", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading the index and the ICD-10 table…")
def service(version: str) -> Service:
    return Service(version)


with st.sidebar:
    st.header("Settings")
    version = st.radio("System prompt", ["v3", "v2", "v1"], help="v1: one sentence. v2: grounding rules. v3: v2 + one batched lookup.")
    st.caption(f"Answer model: `{ANSWER_MODEL}` (thinking: {ANSWER_THINKING})")
    st.caption(f"Judge: `{judge.judge_name()}`")
    with st.expander(f"Prompt {version}"):
        st.code((ROOT / "prompts" / f"system_{version}.md").read_text(), language="markdown")
    st.header("Failure demos")
    sim_json = st.checkbox("Cut the first JSON answer in half", help="Shows the validation and one-repair path.")
    sim_judge = st.checkbox("Judge is down", help="Shows the service failing closed instead of answering unchecked.")

st.title("🩺 Grounded Coding Assistant")
st.caption("Answers coding questions only from the clinical notes and coding rules in the corpus, with citations, tool-sourced ICD-10 codes and review flags.")

ask_tab, eval_tab, arch_tab, docs_tab = st.tabs(["Ask", "Evaluation", "How it works", "Documents"])

# ---------------------------------------------------------------- Ask
with ask_tab:
    examples = {"(type your own)": ""} | {f'{c["id"]} · {c["tests"]}': c["question"] for c in CASES}
    pick = st.selectbox("Example question", list(examples))
    question = st.text_input("Question", value=examples[pick])
    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Running the pipeline…"):
            svc = service(version)
            svc.simulate_truncated_json, judge.simulate_outage = sim_json, sim_judge
            try:
                st.session_state.result = svc.answer(question)
            finally:
                svc.simulate_truncated_json, judge.simulate_outage = False, False
            st.session_state.version = version

    resp = st.session_state.get("result")
    if resp:
        icon, color = STATUS_STYLE[resp.status]
        st.markdown(f"### {icon} :{color}[{resp.status}]")
        st.write(resp.answer)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Suggested codes")
            st.caption("Every code here came from the icd10_lookup tool.")
            for c in resp.suggested_codes:
                st.success(f"**{c.code}** · {c.description}\n\n{c.reason}")
            if not resp.suggested_codes:
                st.write("—")
        with c2:
            st.subheader("Not supported")
            st.caption("Codes a reader might expect, and why the documentation does not support them.")
            for c in resp.not_supported_codes:
                st.error(f"**{c.code}** · {c.description}\n\n{c.reason}")
            if not resp.not_supported_codes:
                st.write("—")

        st.subheader("Human review")
        if resp.requires_coder_confirmation:
            st.info("Submission gate: a certified coder must confirm these codes before they enter a chart or a payer submission.")
        if resp.needs_human_review:
            for r in resp.review_reasons:
                st.warning(r)
        else:
            st.write("No review flags.")
        for m in resp.missing_information:
            st.caption(f"Missing: {m}")

        st.subheader("Citations")
        idx = service(st.session_state.version).index
        for c in resp.citations:
            mark = "✅ verified" if c.verified else "⚠️ not verified"
            support = f" · support {c.support}" if c.support is not None else ""
            with st.expander(f"[{c.chunk_id}] {mark}{support} — {c.claim}"):
                st.markdown(f"**Quote:** “{c.quote}”")
                chunk = idx.by_id.get(c.chunk_id)
                if chunk:
                    st.caption(chunk.label)
                    st.text(chunk.text)

        st.subheader("What the pipeline did")
        m = resp.meta
        t = m.get("timings_ms", {})
        steps = [
            ("1. Scope check (judge)", "scope", "Is this a coding question, treatment advice, or unrelated?"),
            ("2. Retrieval", "retrieve", "Patient notes first, then rules searched with the notes' own text."),
            ("3. Sufficiency check (judge)", "sufficiency", f"Can the question be answered from these chunks? → {m.get('answerable', '—')}"),
            ("4. Tool loop (answer model)", "tool_loop", "The model calls icd10_lookup; our code runs it (max rounds capped)."),
            ("5. Structured answer", "answer", "JSON in the schema, validated; one repair if invalid."),
            ("6. Checks", "support_check", f"Codes must come from the tool; each claim and the whole answer checked by the judge (whole answer: {m.get('answer_grounded', '—')})."),
        ]
        for name, key, what in steps:
            if key in t:
                st.markdown(f"**{name}** — {t[key]} ms  \n{what}")
        st.markdown(f"**Total: {t.get('total', 0) / 1000:.1f} s**")

        if m.get("retrieved"):
            with st.expander("Retrieved chunks"):
                for r in m["retrieved"]:
                    kind = "rule" if r["chunk_id"].startswith("P") else "note"
                    chunk = idx.by_id[r["chunk_id"]]
                    st.markdown(f"`{r['chunk_id']}` ({kind}, similarity {r['similarity']}) — {chunk.label}")
        if m.get("repairs"):
            with st.expander("Validation repairs"):
                for i, problems in enumerate(m["repairs"], 1):
                    st.markdown(f"Attempt {i} failed: " + "; ".join(str(p) for p in problems))
        if m.get("tool_calls"):
            with st.expander("Tool calls"):
                for call in m["tool_calls"]:
                    st.markdown(f"icd10_lookup({call['conditions']}) → {', '.join(call['returned'])}")
        if m.get("usage"):
            with st.expander("Tokens"):
                st.table([{"model": k, **v} for k, v in m["usage"].items()])
        with st.expander("Raw JSON response"):
            st.json(json.loads(resp.model_dump_json()))

# ---------------------------------------------------------------- Evaluation
with eval_tab:
    st.write("Eight questions, each built around one trap. A case passes only if status, citations, expected codes, "
             "forbidden (trap) codes and grounding all check out, scored by code.")
    with st.expander("The eval set"):
        st.table([{"id": c["id"], "question": c["question"], "tests": c["tests"], "expected": c["expected_status"],
                   "must cite": ", ".join(c["must_cite"]), "expected codes": ", ".join(c["expected_codes"]),
                   "trap codes": ", ".join(c["forbidden_codes"])} for c in CASES])

    if st.button(f"Run the eval now with prompt {version} (about 2 minutes)"):
        from run_evals import score

        rows, bar = [], st.progress(0.0)
        for i, case in enumerate(CASES):
            r = service(version).answer(case["question"])
            s = score(case, r)
            rows.append({"id": case["id"], "result": "PASS" if s["passed"] else "FAIL", "status": r.status,
                         "codes": ", ".join(sorted(c.code for c in r.suggested_codes)),
                         "failed checks": ", ".join(k for k, ok in s["checks"].items() if not ok),
                         "seconds": round(r.meta["timings_ms"]["total"] / 1000, 1)})
            bar.progress((i + 1) / len(CASES))
        st.metric("Passed", f'{sum(r["result"] == "PASS" for r in rows)}/{len(rows)}')
        st.table(rows)

    st.subheader("Saved runs")
    for v in ["v1", "v2", "v3"]:
        path = ROOT / "evals" / f"results_{v}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        passed = sum(r["passed"] for r in rows)
        avg = sum(r["seconds"] for r in rows) / len(rows)
        st.markdown(f"**Prompt {v}: {passed}/{len(rows)} passed, {avg:.1f} s average**")
        st.table([{"id": r["id"], "result": "PASS" if r["passed"] else "FAIL", "status": r["status"],
                   "codes": ", ".join(r["suggested"]),
                   "failed checks": ", ".join(k for k, ok in r["checks"].items() if not ok), "seconds": r["seconds"]} for r in rows])

# ---------------------------------------------------------------- Architecture
with arch_tab:
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11];
  q [label="Question"];
  scope [label="Scope check\\n(judge)", shape=diamond];
  oos [label="out_of_scope"];
  notes [label="Search patient notes\\n(BM25 + embeddings, RRF)"];
  rules [label="Search rules with\\nquestion + note text"];
  suff [label="Answerable from\\nthese chunks?\\n(judge)", shape=diamond];
  ie [label="insufficient_evidence"];
  loop [label="Answer model\\n+ icd10_lookup tool\\n(capped loop)"];
  json [label="Structured JSON\\nvalidate, repair once"];
  checks [label="Codes from tool only\\nClaims + whole answer\\nchecked (judge)"];
  out [label="Response\\n+ review flags"];
  q -> scope; scope -> oos [label="not coding"]; scope -> notes [label="coding"];
  notes -> rules -> suff; suff -> ie [label="not"]; suff -> loop [label="fully / partially"];
  loop -> json -> checks -> out;
}
""")
    st.markdown(
        "- **Grounding:** the model only sees retrieved chunks; every claim and the whole answer are checked against them.\n"
        "- **Codes:** only from the `icd10_lookup` tool; any other code is removed and flagged.\n"
        "- **Refusals:** out-of-scope questions stop before retrieval; unanswerable ones stop before the answer model.\n"
        "- **Human in the loop:** flagged answers go to a coder first; every code needs coder confirmation before submission.\n"
        "- Design decisions and the options considered: `DECISIONS.md`."
    )

# ---------------------------------------------------------------- Documents
with docs_tab:
    st.caption("All documents are synthetic. N = patient notes, P = coding guideline and payer policies.")
    for path in sorted((ROOT / "data" / "docs").glob("*.md")):
        with st.expander(path.stem):
            st.markdown(path.read_text())
