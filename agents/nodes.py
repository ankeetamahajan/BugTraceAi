
import re

from agents.state import InvestigationState

from rag.retrieval import retrieve_evidence

from rag.generator import (
    generate_investigation,
    fallback_report
)


def add_trace(state, message):

    return state.get("trace", []) + [message]


def initialize_node(state: InvestigationState):

    return {
        "attempts": 0,
        "max_attempts": 2,
        "broadened_search": False,
        "evidence": [],
        "evidence_sufficient": False,
        "report": {},
        "trace": ["Investigation started"]
    }


def clarification_node(state: InvestigationState):

    report = fallback_report(
        "Please provide more details about "
        "the software error."
    )

    report["status"] = "clarification_required"

    return {
        "route": "clarify",
        "report": report,
        "trace": add_trace(
            state,
            "Additional information requested"
        )
    }


def retrieve_node(state: InvestigationState):

    broadened = state.get(
        "broadened_search", False
    )

    evidence = retrieve_evidence(
        query=state["query"],
        language=state.get("language"),

        framework=(
            None if broadened
            else state.get("framework")
        ),

        environment=(
            None if broadened
            else state.get("environment")
        ),

        category=(
            None if broadened
            else state.get("category")
        )
    )

    attempt = state.get("attempts", 0) + 1

    return {
        "route": "rag",
        "evidence": evidence,
        "attempts": attempt,
        "trace": add_trace(
            state,
            f"Retrieval attempt {attempt}: "
            f"{len(evidence)} evidence records"
        )
    }


def extract_terms(text):

    stopwords = {
        "the", "is", "a", "an", "in", "of",
        "to", "and", "my", "how", "why",
        "what", "can", "i", "it", "this",
        "error", "problem", "not", "with",
        "inside", "application"
    }

    words = re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )

    return {
        word
        for word in words
        if word not in stopwords
        and len(word) >= 2
    }


def check_evidence_node(
    state: InvestigationState
):

    evidence = state.get("evidence", [])

    query_terms = extract_terms(
        state["query"]
    )

    relevant_evidence = []

    # Preliminary lexical relevance check.
    # This is a heuristic, not a calibrated
    # factual confidence measurement.

    for item in evidence:

        evidence_terms = extract_terms(
            item["title"] + " " + item["content"]
        )

        overlap = (
            query_terms & evidence_terms
        )

        required_overlap = min(
            2,
            len(query_terms)
        )

        if (
            required_overlap > 0
            and len(overlap) >= required_overlap
        ):

            relevant_evidence.append(item)

    sufficient = bool(relevant_evidence)

    message = (
        "Preliminary evidence check passed"
        if sufficient
        else "No sufficiently matching evidence"
    )

    return {
        "evidence": relevant_evidence,
        "evidence_sufficient": sufficient,
        "trace": add_trace(state, message)
    }


def broaden_search_node(
    state: InvestigationState
):

    return {
        "broadened_search": True,
        "trace": add_trace(
            state,
            "Retrying with relaxed optional filters"
        )
    }


def generate_node(state: InvestigationState):

    try:

        report = generate_investigation(
            query=state["query"],
            evidence=state["evidence"]
        )

        return {
            "report": report,
            "trace": add_trace(
                state,
                "LLM report status: "
                + report["status"]
            )
        }

    except Exception as error:

        return {
            "report": {
                "status": "error",
                "error_category": "Generation failure",
                "summary": (
                    "The investigation report "
                    "could not be generated."
                ),
                "error_type": type(error).__name__,
                "possible_causes": [],
                "recommended_fixes": [],
                "verification_steps": [],
                "missing_information": [],
                "sources": []
            },
            "trace": add_trace(
                state,
                "LLM generation failed"
            )
        }


def abstain_node(state: InvestigationState):

    existing = state.get("report", {})

    if existing.get("status") == "insufficient_evidence":

        report = existing

    else:

        report = fallback_report(
            "The knowledge base does not contain "
            "sufficient supporting evidence."
        )

    return {
        "report": report,
        "trace": add_trace(
            state,
            "Investigation ended without guessing"
        )
    }


def finish_node(state: InvestigationState):

    report = dict(state["report"])

    trace = add_trace(
        state,
        "Investigation completed"
    )

    report["agent_details"] = {
        "route": state.get("route", "unknown"),

        "retrieval_attempts": state.get(
            "attempts", 0
        ),

        "broadened_search": state.get(
            "broadened_search", False
        ),

        "evidence_count": len(
            state.get("evidence", [])
        ),

        "execution_trace": trace
    }

    report["retrieved_evidence"] = [
        {
            "document_id": item["document_id"],
            "chunk_id": item["chunk_id"],
            "title": item["title"],
            "reranker_score": item["reranker_score"]
        }
        for item in state.get("evidence", [])
    ]

    return {
        "report": report,
        "trace": trace
    }
