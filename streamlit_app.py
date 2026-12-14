
import streamlit as st
import os

from rag.document_loader import load_pdf
from rag.text_splitter import split_text_into_chunks
from rag.vector_store import create_vector_store
from agents.orchestrator import run_researchmate_workflow
@st.cache_resource
def load_research_data():

    wayback_path = "data/uploads/wayback.SHREYA.pdf"
    federated_path = "data/uploads/shreya s  seminar .pdf"

    # Extract text from both PDFs
    wayback_text = load_pdf(wayback_path)
    federated_text = load_pdf(federated_path)

    # Split documents into chunks
    wayback_chunks = split_text_into_chunks(wayback_text)
    federated_chunks = split_text_into_chunks(federated_text)

    # Store both papers in ChromaDB
    vector_store = create_vector_store(
        wayback_chunks,
        document_id="wayback"
    )

    create_vector_store(
        federated_chunks,
        document_id="federated_learning"
    )

    return vector_store, wayback_text, federated_text
# Page configuration
st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide"
)
vector_store, wayback_text, federated_text = load_research_data()

# Custom styling
st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #2563eb;
    }
    .subtitle {
        font-size: 16px;
        color: #64748b;
    }
</style>
""", unsafe_allow_html=True)

# Application header
st.markdown(
    '<p class="main-title">ResearchMate AI</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Your AI-powered research paper analysis assistant</p>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
st.sidebar.title("ResearchMate AI")
st.sidebar.write("Research Assistant")

page = st.sidebar.radio(
    "Choose a feature",
    [
        "Home",
        "Research Analysis",
        "Summarization",
        "Paper Comparison",
        "Answer Verification"
    ]
)

# Main dashboard
if page == "Home":
    st.subheader("Welcome to ResearchMate AI")
    st.write(
        "Upload and analyse research papers using "
        "Retrieval-Augmented Generation and specialised AI agents."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.info("📄 Research Analysis")
        st.write("Ask questions and explore research papers.")

        st.info("📝 Summarization")
        st.write("Generate structured research paper summaries.")

    with col2:
        st.info("🔍 Paper Comparison")
        st.write("Compare objectives, methods and findings.")

        st.info("✅ Answer Verification")
        st.write("Check whether AI-generated answers are supported.")

elif page == "Research Analysis":
    st.subheader("Research Analysis")

    selected_paper = st.selectbox(
        "Select a research paper:",
        ["WAYBACK", "Federated Learning"]
    )

    question = st.text_area(
        "Enter your research question:",
        placeholder="What is the main objective of this research paper?"
    )

    if st.button("Analyse Research Paper"):
        if question.strip():

            document_id = (
                "wayback"
                if selected_paper == "WAYBACK"
                else "federated_learning"
            )

            inputs = {
                "question": question,
                "vector_store": vector_store,
                "document_id": document_id,
                "paper1_text": wayback_text,
                "paper2_text": federated_text,
                "generated_answer": ""
            }

            with st.spinner("ResearchMate AI agents are working..."):
                result = run_researchmate_workflow(inputs)

            st.markdown("### Research Analysis Result")
            st.markdown(result)

        else:
            st.warning("Please enter a question.")
elif page == "Summarization":
    st.subheader("Research Paper Summarization")

    selected_paper = st.selectbox(
        "Select a research paper:",
        ["WAYBACK", "Federated Learning"],
        key="summary_paper"
    )

    if st.button("Summarise Research Paper"):
        document_id = (
            "wayback"
            if selected_paper == "WAYBACK"
            else "federated_learning"
        )

        inputs = {
            "question": "Summarise this research paper.",
            "vector_store": vector_store,
            "document_id": document_id,
            "paper1_text": wayback_text,
            "paper2_text": federated_text,
            "generated_answer": ""
        }

        with st.spinner("Summarization Agent is working..."):
            result = run_researchmate_workflow(inputs)

        st.markdown("### Summary")
        st.markdown(result)

elif page == "Paper Comparison":
    st.subheader("Compare Research Papers")

    if st.button("Compare Research Papers"):

        inputs = {
            "question": "Compare these two research papers.",
            "vector_store": vector_store,
            "document_id": "wayback",
            "paper1_text": wayback_text,
            "paper2_text": federated_text,
            "generated_answer": ""
        }

        with st.spinner("Comparison Agent is working..."):
            result = run_researchmate_workflow(inputs)

        st.markdown("### Comparative Analysis")
        st.markdown(result)

elif page == "Answer Verification":
    st.subheader("Verify AI-Generated Answers")

    selected_paper = st.selectbox(
        "Select a research paper:",
        ["WAYBACK", "Federated Learning"],
        key="verification_paper"
    )

    answer = st.text_area(
        "Enter the AI-generated answer to verify:"
    )

    if st.button("Verify Answer"):
        if answer.strip():

            document_text = (
                wayback_text
                if selected_paper == "WAYBACK"
                else federated_text
            )

            from agents.verification_agent import run_verification_agent

            with st.spinner("Verification Agent is working..."):
                result = run_verification_agent(
                    document_text,
                    answer
                )

            st.markdown("### Verification Report")
            st.markdown(result)

        else:
            st.warning("Please enter an answer to verify.")
