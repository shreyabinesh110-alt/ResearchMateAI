
from rag.document_loader import load_pdf
from rag.text_splitter import split_text_into_chunks
from rag.vector_store import create_vector_store

from agents.orchestrator import run_researchmate_workflow


# ---------------------------------
# Load WAYBACK research paper
# ---------------------------------

print("\nLoading WAYBACK research paper...")

wayback_path = "data/uploads/wayback.SHREYA.pdf"

wayback_text = load_pdf(wayback_path)

wayback_chunks = split_text_into_chunks(wayback_text)

vector_store = create_vector_store(
    wayback_chunks,
    document_id="wayback"
)


# ---------------------------------
# Load Federated Learning paper
# ---------------------------------

print("\nLoading Federated Learning research paper...")

federated_path = "data/uploads/shreya s  seminar .pdf"

federated_text = load_pdf(federated_path)

federated_chunks = split_text_into_chunks(federated_text)

vector_store = create_vector_store(
    federated_chunks,
    document_id="federated_learning"
)


# ---------------------------------
# User request
# ---------------------------------

inputs = {
    "question": "What is the main objective of the WAYBACK project?",
    "vector_store": vector_store,
    "document_id": "wayback",
    "paper1_text": wayback_text,
    "paper2_text": federated_text,
    "generated_answer": ""
}
print("\nStarting automatic LangGraph workflow...")

answer = run_researchmate_workflow(inputs)


print("\n========== RESEARCHMATE AI ==========")
print("\nAUTOMATIC AGENT OUTPUT:")
print(answer)

print("\n=====================================")
