from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Tokens used by one LLM call."""

    prompt_tokens: int = Field(..., description="Tokens sent to the model (system prompt, resume and question).")
    completion_tokens: int = Field(..., description="Tokens the model generated.")
    total_tokens: int = Field(..., description="prompt_tokens + completion_tokens.")
