"""Settings in one place, so every threshold the write-up mentions can be found here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
JEV_API_KEY = os.environ.get("JEV_API_KEY", "")

DOCS_DIR = ROOT / "data" / "docs"
ICD10_PATH = ROOT / "data" / "icd10.json"
INDEX_DIR = ROOT / "index"
PROMPTS_DIR = ROOT / "prompts"

# Models
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "gemini-3.8-flash")
# Google: "low" is for latency and cost reduction on simple instruction following.
# The default ("high") spent most of each request thinking. Not "minimal": in earlier
# work minimal thinking produced invented answers.
ANSWER_THINKING = os.environ.get("ANSWER_THINKING", "low")
CHEAP_MODEL = os.environ.get("CHEAP_MODEL", "gemini-3.5-flash-lite")  # context lines at index time
# Judge fallback (no Jev key). flash-lite gave different answers on repeated runs of the same
# question (2 "not", 2 "fully", 2 "partially" in 6 runs); 3.8-flash at low thinking was consistent.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.8-flash")
EMBED_MODEL = "gemini-embedding-001"

# Chunking (decision 1). ~220 words is roughly 300 tokens.
MAX_CHUNK_WORDS = 220
OVERLAP_WORDS = 30

# Retrieval (decision 2)
TOP_K_NOTES = 5  # patient note chunks
TOP_K_RULES = 3  # coding guideline and payer policy chunks, searched separately
RRF_K = 60
# Below this best cosine similarity the corpus has nothing on the topic (decision 3).
MIN_SIMILARITY = 0.55

# Tool loop (decision 5): a hard cap, because an unbounded loop called the tool 9 times in testing.
MAX_TOOL_ROUNDS = 4

# Judge thresholds (decision 7): a claim below this support probability is removed and flagged.
MIN_SUPPORT = 0.5

PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v3")
