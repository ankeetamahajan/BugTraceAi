
import json

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError
)

from rag.llm import generate_response
from rag.prompts import build_messages


class CitedClaim(BaseModel):

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)

    citations: list[str] = Field(
        min_length=1
    )


class InvestigationReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "answered",
        "insufficient_evidence"
    ]

    error_category: str = Field(min_length=1)

    summary: str = Field(min_length=1)

    possible_causes: list[CitedClaim] = (
        Field(default_factory=list)
    )

    recommended_fixes: list[CitedClaim] = (
        Field(default_factory=list)
    )

    verification_steps: list[CitedClaim] = (
        Field(default_factory=list)
    )

    missing_information: list[str] = (
        Field(default_factory=list)
    )


def parse_response(response):

    text = response.strip()

    if text.startswith("```"):

        lines = text.splitlines()

        if (
            len(lines) >= 3
            and lines[-1].strip() == "```"
        ):
            text = "\n".join(lines[1:-1])

    data = json.loads(text)

    return InvestigationReport.model_validate(
        data
    )


def validate_citations(report, evidence):

    allowed_ids = {
        item["chunk_id"]
        for item in evidence
    }

    claims = (
        report.possible_causes
        + report.recommended_fixes
        + report.verification_steps
    )

    for claim in claims:

        if not claim.text.strip():
            raise ValueError("Empty claim detected.")

        for citation in claim.citations:

            if citation not in allowed_ids:

                raise ValueError(
                    f"Unknown citation: {citation}"
                )

    if not report.summary.strip():
        raise ValueError("Empty summary.")

    if report.status == "answered":

        if not report.possible_causes:
            raise ValueError(
                "Answered report has no causes."
            )

        if not report.recommended_fixes:
            raise ValueError(
                "Answered report has no fixes."
            )

        if not report.verification_steps:
            raise ValueError(
                "Answered report has no verification."
            )

    else:

        if claims:
            raise ValueError(
                "Insufficient-evidence report "
                "must not contain technical claims."
            )

        if not any(
            item.strip()
            for item in report.missing_information
        ):
            raise ValueError(
                "Missing information must be specified."
            )

    return True


def fallback_report(message):

    return {
        "status": "insufficient_evidence",
        "error_category": "Undetermined",
        "summary": message,
        "possible_causes": [],
        "recommended_fixes": [],
        "verification_steps": [],
        "missing_information": [
            "Complete error traceback",
            "Programming environment details",
            "Relevant configuration files"
        ],
        "sources": []
    }


def generate_investigation(query, evidence):

    if not query.strip():

        raise ValueError(
            "Query cannot be empty."
        )

    if not evidence:

        return fallback_report(
            "No supporting evidence was retrieved."
        )

    messages = build_messages(
        query,
        evidence
    )

    for attempt in range(2):

        response = generate_response(
            messages
        )

        try:

            report = parse_response(response)

            validate_citations(
                report,
                evidence
            )

            result = report.model_dump()

            used_ids = {
                citation
                for claim in (
                    report.possible_causes
                    + report.recommended_fixes
                    + report.verification_steps
                )
                for citation in claim.citations
            }

            result["sources"] = [
                {
                    "chunk_id": item["chunk_id"],
                    "document_id": item["document_id"],
                    "title": item["title"],
                    "source_type": item["source_type"],
                    "source_url": item["source_url"]
                }
                for item in evidence
                if item["chunk_id"] in used_ids
            ]

            return result

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError
        ):

            if attempt == 0:

                messages.append({
                    "role": "assistant",
                    "content": response
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "Correct the previous response. "
                        "Return valid JSON matching "
                        "the requested structure. "
                        "Use only supplied chunk IDs. "
                        "Do not invent information."
                    )
                })

    raise RuntimeError(
        "LLM output failed structural or "
        "citation validation after two attempts."
    )
