import os

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()

# Free OpenRouter models often answer 429 (rate limited). The SDK retries 429s and 5xx
# with exponential backoff (0.5s, 1s, 2s, 4s, then 8s), honouring Retry-After; its
# default of 2 retries gives up after ~1.5s, too soon for a free model. 6 retries
# wait up to ~23s in total. Override with OPENROUTER_MAX_RETRIES.
DEFAULT_MAX_RETRIES = 6


def _client_options() -> dict:
    return {
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "max_retries": int(os.environ.get("OPENROUTER_MAX_RETRIES", DEFAULT_MAX_RETRIES)),
    }


def make_client() -> AsyncOpenAI:
    """An async OpenAI-compatible client for OpenRouter, configured from .env."""
    return AsyncOpenAI(**_client_options())


def make_sync_client() -> OpenAI:
    """A blocking OpenAI-compatible client for OpenRouter, configured from .env."""
    return OpenAI(**_client_options())


def model_name() -> str:
    return os.environ["OPENROUTER_MODEL"]
