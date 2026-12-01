
from agents.state import InvestigationState


def select_route(state: InvestigationState):

    query = state["query"].strip().lower()

    vague_queries = {
        "help",
        "error",
        "not working",
        "something went wrong",
        "my application is not working",
        "fix my code",
        "fix this",
        "bug"
    }

    if not query or query in vague_queries:
        return "clarify"

    return "retrieve"


def route_after_retrieval(
    state: InvestigationState
):

    if state.get("evidence_sufficient", False):
        return "generate"

    has_optional_filters = any(
        state.get(field)
        for field in (
            "framework",
            "environment",
            "category"
        )
    )

    if (
        state.get("attempts", 0)
        < state.get("max_attempts", 2)
        and not state.get("broadened_search", False)
        and has_optional_filters
    ):

        return "broaden"

    return "abstain"


def route_after_generation(
    state: InvestigationState
):

    report = state.get("report", {})

    if report.get("status") == "answered":
        return "finish"

    if report.get("status") == "error":
        return "finish"

    return route_after_retrieval({
        **state,
        "evidence_sufficient": False
    })
