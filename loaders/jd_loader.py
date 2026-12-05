from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_JD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_JD_CHARS = 30_000  # plenty for any JD; keeps the LLM prompt bounded
MIN_JD_CHARS = 50
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class JDError(ValueError):
    """The uploaded job description cannot be used; the message is safe to show the user."""


def extract_jd_text(filename: str, data: bytes) -> str:
    """Return the text of an uploaded job description (PDF, TXT or MD)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise JDError(f"Unsupported file type '{ext or filename}'. Upload a PDF, TXT or MD file.")
    if len(data) > MAX_JD_BYTES:
        raise JDError("The file is larger than 5 MB.")

    if ext == ".pdf":
        try:
            reader = PdfReader(BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except (PdfReadError, ValueError) as exc:
            raise JDError("The PDF could not be read.") from exc
    else:
        text = data.decode("utf-8", errors="replace")

    return clean_jd_text(text)


def clean_jd_text(text: str) -> str:
    """Normalise pasted or extracted JD text and check it is long enough to analyse."""
    text = text.strip()
    if len(text) < MIN_JD_CHARS:
        raise JDError(
            "The job description has too little text to analyse. If it is a scanned PDF, "
            "paste the text instead."
        )
    return text[:MAX_JD_CHARS]
