"""HTTP endpoint for the same pipeline.

    uvicorn api:app --port 8000
    curl -s localhost:8000/answer -H 'content-type: application/json' \
         -d '{"question": "Can COPD be coded for Patient D?"}'
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from raapid.pipeline import Service
from raapid.schema import Response

app = FastAPI(title="Grounded Coding Assistant")
service = Service()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/answer", response_model=Response)
def answer(q: Question) -> Response:
    return service.answer(q.question)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "prompt_version": service.prompt_version}
