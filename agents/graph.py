
import time

from functools import lru_cache

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from agents.state import InvestigationState

from agents.router import (
    select_route,
    route_after_retrieval,
    route_after_generation
)

from agents.nodes import (
    initialize_node,
    clarification_node,
    retrieve_node,
    check_evidence_node,
    broaden_search_node,
    generate_node,
    abstain_node,
    finish_node
)


@lru_cache(maxsize=1)
def build_agent():

    workflow = StateGraph(
        InvestigationState
    )

    # Register nodes
    workflow.add_node(
        "initialize", initialize_node
    )

    workflow.add_node(
        "clarify", clarification_node
    )

    workflow.add_node(
        "retrieve", retrieve_node
    )

    workflow.add_node(
        "check_evidence", check_evidence_node
    )

    workflow.add_node(
        "broaden", broaden_search_node
    )

    workflow.add_node(
        "generate", generate_node
    )

    workflow.add_node(
        "abstain", abstain_node
    )

    workflow.add_node(
        "finish", finish_node
    )

    # Starting point
    workflow.add_edge(
        START, "initialize"
    )

    # Select initial route
    workflow.add_conditional_edges(
        "initialize",
        select_route,
        {
            "clarify": "clarify",
            "retrieve": "retrieve"
        }
    )

    workflow.add_edge(
        "clarify", "finish"
    )

    workflow.add_edge(
        "retrieve", "check_evidence"
    )

    # Evaluate retrieved evidence
    workflow.add_conditional_edges(
        "check_evidence",
        route_after_retrieval,
        {
            "generate": "generate",
            "broaden": "broaden",
            "abstain": "abstain"
        }
    )

    # Retry retrieval
    workflow.add_edge(
        "broaden", "retrieve"
    )

    # Decide what to do after generation
    workflow.add_conditional_edges(
        "generate",
        route_after_generation,
        {
            "finish": "finish",
            "broaden": "broaden",
            "abstain": "abstain"
        }
    )

    workflow.add_edge(
        "abstain", "finish"
    )

    workflow.add_edge(
        "finish", END
    )

    return workflow.compile()


def run_agent(
    query,
    language=None,
    framework=None,
    environment=None,
    category=None
):

    start_time = time.perf_counter()

    agent = build_agent()

    initial_state = {
        "query": query.strip(),
        "language": language,
        "framework": framework,
        "environment": environment,
        "category": category
    }

    result = agent.invoke(
        initial_state,
        config={
            "recursion_limit": 20
        }
    )

    report = result["report"]

    report["agent_details"][
        "total_time_seconds"
    ] = round(
        time.perf_counter() - start_time,
        3
    )

    return report


if __name__ == "__main__":

    agent = build_agent()

    print("BugTrace AI - LangGraph Workflow")
    print(agent.get_graph().draw_mermaid())
