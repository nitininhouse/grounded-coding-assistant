"""Decision 6: the JSON shapes, and the rules a valid answer must meet.

`Draft` is what the answering model must produce. `Response` is what the service
returns, after our checks have run. Pydantic enforces the shape; `rule_errors`
enforces the sense (things a schema alone cannot express)."""
import re
from typing import Literal

from pydantic import BaseModel, Field

CODE_RE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")


class DraftCitation(BaseModel):
    chunk_id: str = Field(description="The id of the chunk, e.g. N3#2.")
    quote: str = Field(description="A sentence copied from that chunk.")
    claim: str = Field(description="The statement in the answer that this chunk supports.")


class DraftCode(BaseModel):
    code: str = Field(description="An ICD-10-CM code returned by icd10_lookup.")
    reason: str = Field(description="Why the documentation supports, or does not support, this code.")


class Draft(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(description="A short answer for a medical coder, with [chunk_id] references.")
    citations: list[DraftCitation]
    suggested_codes: list[DraftCode] = Field(description="Codes the documentation supports.")
    not_supported_codes: list[DraftCode] = Field(
        description="Codes a reader might expect but the documentation does not support, with the reason."
    )
    missing_information: list[str] = Field(description="Information needed for a complete answer that the documents lack.")


def rule_errors(draft: Draft, allowed_chunk_ids: set[str]) -> list[str]:
    """Rules beyond the schema. Each message is written so it can be sent back to the
    model as a repair instruction."""
    errors = []
    if draft.status == "answered" and not draft.citations:
        errors.append("status is 'answered' but there are no citations; cite the chunks the answer relies on.")
    if draft.status == "insufficient_evidence" and draft.suggested_codes:
        errors.append("status is 'insufficient_evidence' but codes are suggested; an unsupported answer cannot suggest codes.")
    for c in draft.citations:
        if c.chunk_id not in allowed_chunk_ids:
            errors.append(f"citation {c.chunk_id} is not one of the provided chunks ({', '.join(sorted(allowed_chunk_ids))}).")
    for c in draft.suggested_codes + draft.not_supported_codes:
        if not CODE_RE.match(c.code):
            errors.append(f"'{c.code}' is not a valid ICD-10-CM code format.")
    return errors


class Citation(BaseModel):
    chunk_id: str
    quote: str
    claim: str
    verified: bool
    support: float | None = None  # judge's probability that the chunk supports the claim


class Code(BaseModel):
    code: str
    description: str
    reason: str


class Response(BaseModel):
    status: Literal["answered", "insufficient_evidence", "out_of_scope", "error"]
    answer: str
    citations: list[Citation] = []
    suggested_codes: list[Code] = []
    not_supported_codes: list[Code] = []
    missing_information: list[str] = []
    review_reasons: list[str] = []
    needs_human_review: bool = False
    requires_coder_confirmation: bool = False  # decision 9: the submission gate
    meta: dict = {}
