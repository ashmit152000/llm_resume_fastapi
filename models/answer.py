from typing import Any, Literal

from pydantic import BaseModel, Field

from models.strict_schema import strict_json_schema


class Answer(BaseModel):
    role: Literal["assistant"] = Field(
        "assistant", description="The role of the message author. Always 'assistant'."
    )
    answer: str = Field(
        ...,
        description=(
            "The answer to the user's question, based only on the resume. If the resume does "
            "not contain the information, say so."
        ),
    )

    @classmethod
    def strict_json_schema(cls) -> dict[str, Any]:
        """The JSON schema in the form required by OpenAI structured outputs (strict mode)."""
        return strict_json_schema(cls)
