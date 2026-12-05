import re

from pydantic import BaseModel, EmailStr, Field, field_validator

# Optional leading "+", then digits with optional spaces, dots, dashes or parentheses.
PHONE_PATTERN = re.compile(r"^\+?[\d\s().-]+$")


class Experience(BaseModel):
    company: str = Field(..., description="The employer's name, e.g. 'Netscribes India Pvt. Ltd.'.")
    role: str = Field(..., description="The job title held, e.g. 'Full Stack Developer'.")
    location: str | None = Field(None, description="Where the job was based, e.g. 'New Delhi, India'.")
    start_date: str = Field(..., description="When the job started, as written on the resume, e.g. 'Nov 2023'.")
    end_date: str = Field(..., description="When the job ended, as written on the resume, or 'Present'.")
    highlights: list[str] = Field(
        default_factory=list,
        description=(
            "Achievements and responsibilities in this job, one bullet per item. Client projects "
            "done within this job (e.g. 'GeM', 'TATA Engage') belong here, not as separate jobs."
        ),
    )


class Education(BaseModel):
    institution: str = Field(..., description="The school or university name.")
    degree: str = Field(..., description="The degree or qualification, e.g. 'Bachelor of Computer Applications'.")
    location: str | None = Field(None, description="Where the institution is, e.g. 'Noida'.")
    start_date: str | None = Field(None, description="When studies started, as written on the resume, e.g. '2019'.")
    end_date: str | None = Field(None, description="When studies ended, as written on the resume, or 'Present'.")
    description: str | None = Field(None, description="Extra details such as focus areas or grades.")


class Project(BaseModel):
    name: str = Field(..., description="The project name, e.g. 'DevTinder'.")
    role: str | None = Field(None, description="The person's role or the project type, e.g. 'Co-Founder' or 'Open-Source npm Package'.")
    technologies_used: list[str] = Field(default_factory=list, description="Technologies used in the project.")
    url: str | None = Field(None, description="A link to the project, if the resume gives one.")
    start_date: str | None = Field(None, description="When the project started, if given.")
    end_date: str | None = Field(None, description="When the project ended, if given.")
    highlights: list[str] = Field(default_factory=list, description="What was built or achieved, one bullet per item.")


class Certification(BaseModel):
    name: str = Field(..., description="The certification name, e.g. 'AWS Certified Developer – Associate'.")
    issuing_organization: str | None = Field(None, description="Who issued it, e.g. 'Amazon Web Services'.")
    date_obtained: str | None = Field(None, description="When it was obtained, as written on the resume, e.g. 'Sep 2022'.")
    expiration_date: str | None = Field(None, description="When it expires, if given.")
    credential_id: str | None = Field(None, description="The credential or license ID, if given.")
    url: str | None = Field(None, description="A verification link, if the resume gives one.")


class Resume(BaseModel):
    name: str = Field(..., description="The full name of the individual.", min_length=2, max_length=100)
    email: EmailStr = Field(..., description="The email address of the individual.")
    phone: str = Field(
        ...,
        description="The phone number of the individual, e.g. '123-456-7890' or '+1 (123) 456-7890'.",
        min_length=7,
        max_length=20,
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("name must contain at least 2 non-space characters")
        return value

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: str) -> str:
        value = value.strip()
        if not PHONE_PATTERN.fullmatch(value):
            raise ValueError(
                "phone may only contain digits, spaces, '-', '.', '(', ')' and a leading '+'"
            )
        digit_count = sum(ch.isdigit() for ch in value)
        if not 7 <= digit_count <= 15:
            raise ValueError("phone must contain between 7 and 15 digits")
        return value
    linkedin: str | None = Field(None, description="LinkedIn profile URL, e.g. 'https://linkedin.com/in/...'.")
    github: str | None = Field(None, description="GitHub profile URL, e.g. 'https://github.com/...'.")
    leetcode: str | None = Field(None, description="LeetCode profile URL, e.g. 'https://leetcode.com/u/...'.")
    summary: str = Field(..., description="A brief summary or objective statement.")
    experience: list[Experience] = Field(..., description="Work experience, one entry per employer and role.")
    education: list[Education] = Field(..., description="Educational qualifications.")
    skills: list[str] = Field(..., description="A list of skills possessed by the individual.")
    certifications: list[Certification] = Field(default_factory=list, description="Certifications and licenses. Leave empty if the resume has none.")
    projects: list[Project] = Field(default_factory=list, description="Personal, open-source or side projects listed in the resume's projects section.")