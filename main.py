import json
import os
from collections.abc import AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from agents.jd_matcher import JDMatcher
from agents.resume_agent import ResumeAgent
from loaders.jd_loader import JDError, clean_jd_text, extract_jd_text
from loaders.resume_loader import load_resume_from_knowledge_base
from models.answer import Answer
from models.resume import Resume
from models.usage import Usage
from rate_limit import ask_limiter, match_limiter

app = FastAPI()

# The chat frontend (rag_ashmit_resume, Next.js) calls this API from the browser.
# In production, set ALLOWED_ORIGINS to its URL(s), comma-separated, e.g. https://my-frontend.vercel.app
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    expose_headers=["Retry-After"],
)

resume = load_resume_from_knowledge_base()
agent = ResumeAgent(resume)
matcher = JDMatcher(resume)


class Question(BaseModel):
    question: str = Field(..., min_length=1, description="A question about the resume.")


def sse(event: str, data: str) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {data}\n\n"


async def stream_answer(question: str) -> AsyncIterator[str]:
    """Stream the agent's answer as Server-Sent Events.

    - "delta" events carry each raw chunk of the Answer JSON as it is generated.
    - One "usage" event carries the tokens the LLM call used (prompt, completion, total).
    - One final "answer" event carries the complete, validated Answer JSON,
      or an "error" event if the LLM call or validation failed.
    """
    text = ""
    try:
        async for item in agent.stream(question):
            if isinstance(item, Usage):
                yield sse("usage", item.model_dump_json())
            else:
                text += item
                yield sse("delta", json.dumps(item))
        answer = Answer.model_validate_json(text)
        yield sse("answer", answer.model_dump_json())
    except ValidationError as exc:
        yield sse("error", json.dumps({"error": "LLM returned invalid Answer JSON", "detail": str(exc)}))
    except Exception as exc:
        yield sse("error", json.dumps({"error": "LLM request failed", "detail": str(exc)}))


def answer_response(question: str) -> StreamingResponse:
    return StreamingResponse(stream_answer(question), media_type="text/event-stream")


@app.get("/", dependencies=[Depends(ask_limiter)])
async def ask_get(question: str = Query(..., min_length=1, description="A question about the resume.")):
    return answer_response(question)


@app.post("/", dependencies=[Depends(ask_limiter)])
async def ask_post(body: Question):
    return answer_response(body.question)


async def stream_match(jd_text: str) -> AsyncIterator[str]:
    """Stream the resume-vs-JD analysis as Server-Sent Events.

    - One "usage" event carries the tokens the LLM call used.
    - One final "match" event carries the JobMatch JSON (analysis + computed match_percentage),
      or an "error" event if the LLM call failed, its output was invalid, or the file was not a JD.
    No "delta" events: the result is only useful once it is complete.
    """
    text = ""
    try:
        async for item in matcher.stream(jd_text):
            if isinstance(item, Usage):
                yield sse("usage", item.model_dump_json())
            else:
                text += item
        result = matcher.to_job_match(text)
        if result.document_type != "job_description":
            yield sse("error", json.dumps({"error": "This doesn't look like a job description." if result.document_type == "other" else "This looks like a resume, not a job description.", "detail": result.summary}))
        else:
            yield sse("match", result.model_dump_json())
    except ValidationError as exc:
        yield sse("error", json.dumps({"error": "LLM returned an invalid match analysis", "detail": str(exc)}))
    except Exception as exc:
        yield sse("error", json.dumps({"error": "LLM request failed", "detail": str(exc)}))


@app.post("/match", dependencies=[Depends(match_limiter)])
async def match_jd(
    file: UploadFile | None = File(None, description="The job description as a PDF, TXT or MD file."),
    jd_text: str | None = Form(None, description="The job description as plain text, instead of a file."),
):
    """Match the resume against a job description: a percentage plus positives and negatives."""
    try:
        if file is not None and file.filename:
            text = extract_jd_text(file.filename, await file.read())
        elif jd_text:
            text = clean_jd_text(jd_text)
        else:
            raise JDError("Upload a job description file or paste its text.")
        if matcher.is_own_resume(text):
            raise JDError("This looks like your own resume, not a job description. Upload the JD instead.")
    except JDError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(stream_match(text), media_type="text/event-stream")


@app.get("/resume", response_model=Resume)
async def get_resume():
    return resume


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
