from agents.task_classifier import classify_research_task
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from agents.research_agent import run_research_analyst
from agents.summary_agent import run_summarization_agent
from agents.comparison_agent import run_comparison_agent
from agents.verification_agent import run_verification_agent


# Define the information shared between agents
class ResearchState(TypedDict, total=False):
    task: str
    question: str
    vector_store: Any
    paper1_text: str
    paper2_text: str
    generated_answer: str
    result: str
    document_id: str
    verification_report: str


# Research Analyst node
def research_node(state: ResearchState):
    result = run_research_analyst(
        state["vector_store"],
        state["question"],
        state["document_id"]
    )

    return {
        "result": result,
        "generated_answer": result
    }


# Summarization node
def summary_node(state: ResearchState):
    result = run_summarization_agent(
        state["vector_store"],
        state["question"],
        state["document_id"]
    )
    return {"result": result}


# Comparison node
def comparison_node(state: ResearchState):
    result = run_comparison_agent(
        state["paper1_text"],
        state["paper2_text"]
    )
    return {"result": result}


# Verification node
def verification_node(state: ResearchState):
    document_text = (
        state["paper1_text"]
        if state["document_id"] == "wayback"
        else state["paper2_text"]
    )

    result = run_verification_agent(
        document_text,
        state["generated_answer"]
    )

    return {"result": result}


def automatic_verification_node(state: ResearchState):
    document_text = (
        state["paper1_text"]
        if state["document_id"] == "wayback"
        else state["paper2_text"]
    )

    verification_report = run_verification_agent(
        document_text,
        state["generated_answer"]
    )

    return {
        "verification_report": verification_report,
        "result": (
            "RESEARCH ANSWER:\n\n"
            + state["generated_answer"]
            + "\n\nVERIFICATION REPORT:\n\n"
            + verification_report
        )
    }

# Decide which agent should run
def route_task(state: ResearchState):
    return classify_research_task(state["question"])


# Create the LangGraph workflow
workflow = StateGraph(ResearchState)

workflow.add_node("research", research_node)
workflow.add_node("summary", summary_node)
workflow.add_node("comparison", comparison_node)
workflow.add_node("verification", verification_node)
workflow.add_node("automatic_verification", automatic_verification_node)

# Route requests to the appropriate agent
workflow.add_conditional_edges(
    START,
    route_task,
    {
        "analysis": "research",
        "summary": "summary",
        "comparison": "comparison",
        "verification": "verification"
    }
)


# Connect each agent to the final output
workflow.add_edge("research", "automatic_verification")
workflow.add_edge("automatic_verification", END)

workflow.add_edge("summary", END)
workflow.add_edge("comparison", END)
workflow.add_edge("verification", END)

# Compile the workflow
researchmate_graph = workflow.compile()


def run_researchmate_workflow(inputs):
    """Run the appropriate ResearchMate AI agent."""

    result = researchmate_graph.invoke(inputs)

    return result["result"]

