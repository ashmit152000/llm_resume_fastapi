import re
from collections.abc import AsyncIterator
from datetime import date

from agents.llm import make_client, model_name
from models.answer import Answer
from models.usage import Usage
from models.resume import Resume

OUT_OF_SCOPE_ANSWER = "This is the out of the scope of the resume. Hence I cannot answer this."

SYSTEM_PROMPT = """You are an assistant that answers questions about one candidate's resume. \
The candidate is {name}; questions may call them by first name, full name, "he", "she" or "they".

In scope: any question about the candidate that the resume below has information for: their \
work experience, jobs, roles, companies, responsibilities and achievements, education, skills, \
projects, certifications, contact details and summary. Questions phrased as requests, such as \
"walk me through...", "tell me about..." or "summarize...", are in scope too: answer them fully \
from the resume, e.g. by going through each job with its dates and key highlights.

Calculations are in scope: when the answer can be worked out from facts in the resume, work it \
out instead of refusing. Examples: total or per-job years of experience from the job dates, how \
long a degree took, how many projects or skills there are, the most recent job. This is not \
inventing anything. Today's date is {today}; a job whose end date is "Present" runs until today. \
For experience durations, use the "Computed experience" figures below, which are already \
calculated exactly, and briefly show how the total is made up.

Rules:
- Use ONLY the resume below. Do not invent anything of your own: no guesses, assumptions, \
general knowledge, opinions or details that are not written in the resume.
- Answer nothing other than what the resume provided to you contains.
- If the question is out of the scope of the resume (it is not about the resume, or the resume \
does not contain the answer and it cannot be calculated from the resume), set "answer" to exactly this sentence and nothing else:
  {out_of_scope}
- Reply with ONLY a JSON object matching the Answer JSON schema: no other text, no markdown.

Computed experience (from the resume's job dates, up to today):
{experience_summary}

Resume (JSON):
{resume_json}"""

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
)}


def parse_month(text: str, today: date) -> tuple[int, int] | None:
    """Parse a resume date like 'Nov 2023', 'November 2023', '2023-11' or 'Present' to (year, month)."""
    text = text.strip().lower()
    if text in {"present", "current", "now", "ongoing", "till date", "to date"}:
        return today.year, today.month
    if m := re.fullmatch(r"([a-z]+)\.?\s+(\d{4})", text):
        month = MONTHS.get(m.group(1)[:3])
        return (int(m.group(2)), month) if month else None
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})", text):
        return int(m.group(1)), int(m.group(2))
    return None


def format_months(months: int) -> str:
    years, rest = divmod(months, 12)
    parts = [f"{years} year{'s' * (years != 1)}"] if years else []
    if rest or not parts:
        parts.append(f"{rest} month{'s' * (rest != 1)}")
    return " ".join(parts)


def job_months(job, today: date) -> int | None:
    """Months in one job, counting both start and end months; None if a date can't be read."""
    start, end = parse_month(job.start_date, today), parse_month(job.end_date, today)
    if not start or not end:
        return None
    return (end[0] - start[0]) * 12 + end[1] - start[1] + 1


def total_experience_months(resume: Resume, today: date) -> int:
    return sum(m for job in resume.experience if (m := job_months(job, today)) is not None)


def experience_summary(resume: Resume, today: date) -> str:
    """List each job's duration and the total, counting both start and end months."""
    lines, total = [], 0
    for job in resume.experience:
        months = job_months(job, today)
        if months is None:
            lines.append(f"- {job.company}: {job.start_date} to {job.end_date} (could not calculate)")
            continue
        total += months
        lines.append(f"- {job.company} ({job.role}): {job.start_date} to {job.end_date} = {format_months(months)}")
    lines.append(f"Total professional experience: {format_months(total)} ({total} months, about {total / 12:.1f} years)")
    return "\n".join(lines)


class ResumeAgent:
    """Answers questions about a resume with an LLM, streaming a JSON Answer."""

    def __init__(self, resume: Resume):
        self.resume = resume
        self.model = model_name()
        self.client = make_client()

    def system_prompt(self) -> str:
        """Build the system prompt for today's date, so "Present" and durations stay current."""
        today = date.today()
        return SYSTEM_PROMPT.format(
            name=self.resume.name,
            today=today.strftime("%d %B %Y"),
            out_of_scope=OUT_OF_SCOPE_ANSWER,
            experience_summary=experience_summary(self.resume, today),
            resume_json=self.resume.model_dump_json(indent=2),
        )

    async def stream(self, question: str) -> AsyncIterator[str | Usage]:
        """Yield the Answer JSON text in chunks as the LLM generates it, then the token Usage.

        With include_usage, the last streamed chunk has no choices and carries the usage.
        """
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt()},
                {"role": "user", "content": question},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": Answer.strict_json_schema(),
                },
            },
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices and (delta := chunk.choices[0].delta.content):
                yield delta
            if chunk.usage:
                yield Usage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                )
