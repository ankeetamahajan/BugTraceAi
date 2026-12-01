
from typing import TypedDict, Any


class InvestigationState(TypedDict, total=False):

    # User input
    query: str
    language: str | None
    framework: str | None
    environment: str | None
    category: str | None

    # Workflow information
    route: str
    attempts: int
    max_attempts: int
    broadened_search: bool

    # Retrieved information
    evidence: list[dict[str, Any]]
    evidence_sufficient: bool

    # Final result
    report: dict[str, Any]

    # Execution history
    trace: list[str]
