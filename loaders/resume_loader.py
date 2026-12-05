import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError
from pypdf import PdfReader

from agents.llm import make_sync_client, model_name
from models.resume import Resume

load_dotenv()

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"

SYSTEM_PROMPT = (
    "You extract structured data from resumes. Return ONLY a JSON object that matches "
    "the given JSON schema. Use only information present in the resume text; do not invent "
    "anything. Fill every field the resume has information for, including optional ones such "
    "as location and url. Copy every bullet point into 'highlights', one item per bullet. "
    "A job's client projects (headings under one employer) are highlights of that job, not "
    "separate jobs. List every project from the projects section. Write the summary from the "
    "resume's content if it has no explicit summary section."
)


def extract_pdf_text(pdf_path: Path) -> str:
    """Return the text of every page of a PDF, joined by newlines."""
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def parse_resume_text(text: str) -> Resume:
    """Ask the LLM to turn raw resume text into a validated Resume."""
    client = make_sync_client()
    response = client.chat.completions.create(
        model=model_name(),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Resume text:\n{text}",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "resume", "schema": Resume.model_json_schema()},
        },
        temperature=0,
    )
    return Resume.model_validate_json(response.choices[0].message.content)


def load_resume_from_pdf(pdf_path: Path, use_cache: bool = True) -> Resume:
    """Load a Resume from a PDF.

    The parsed result is cached next to the PDF as <name>.json and reused until the PDF
    changes or the Resume schema no longer matches it, so the LLM is not called on every app start.
    """
    pdf_path = Path(pdf_path)
    cache_path = pdf_path.with_suffix(".json")

    # On a deploy (Vercel sets VERCEL=1) file mtimes come from the checkout and mean nothing,
    # so trust the committed cache as long as it matches the schema.
    trust_cache = os.environ.get("VERCEL") or os.environ.get("RESUME_TRUST_CACHE")
    if use_cache and cache_path.exists() and (trust_cache or cache_path.stat().st_mtime >= pdf_path.stat().st_mtime):
        try:
            return Resume.model_validate_json(cache_path.read_text())
        except ValidationError:
            pass  # Cache was written with an older schema: parse the PDF again.

    resume = parse_resume_text(extract_pdf_text(pdf_path))
    try:
        cache_path.write_text(resume.model_dump_json(indent=4))
    except OSError:
        pass  # Read-only filesystem (e.g. serverless): keep the parsed resume in memory only.
    return resume


def load_resume_from_knowledge_base(knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR) -> Resume:
    """Load the first PDF found in the knowledge_base folder."""
    pdfs = sorted(Path(knowledge_base_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {knowledge_base_dir}")
    return load_resume_from_pdf(pdfs[0])
