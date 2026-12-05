import copy
from typing import Any

from pydantic import BaseModel


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A model's JSON schema in the form OpenAI structured outputs require in strict mode.

    Strict mode makes the LLM follow the schema exactly, but every object (including nested
    models under "$defs") must list all its properties in "required" and set
    "additionalProperties": false, and "default" and "const" are not supported.
    Optional fields stay optional by allowing null (pydantic already emits anyOf [..., null]).
    """
    schema = copy.deepcopy(model.model_json_schema())

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if "const" in node:
                node["enum"] = [node.pop("const")]
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
                for prop in node["properties"].values():
                    fix(prop)
            for key, value in node.items():
                if key != "properties":
                    fix(value)
        elif isinstance(node, list):
            for item in node:
                fix(item)

    fix(schema)
    return schema
