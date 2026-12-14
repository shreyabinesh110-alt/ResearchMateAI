
import streamlit as st

from rag.document_loader import load_pdf
from rag.text_splitter import split_text_into_chunks
from rag.vector_store import create_vector_store
from agents.orchestrator import run_researchmate_workflow


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #f5f7fc;
    color: #17233c;
    font-family: 'Arial', sans-serif;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101d35, #172c4b);
}

[data-testid="stSidebar"] * {
    color: #f1f5ff;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 9px;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border-color: #354762;
}

/* Main headings */
h1, h2, h3 {
    color: #172b4d !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p {
    color: #52627c;
}

/* Header */
.brand-header {
    background: linear-gradient(110deg, #152a4b, #2459a6);
    padding: 27px 32px;
    border-radius: 17px;
    margin-bottom: 28px;
    color: white;
}

.brand-header h1 {
    color: white !important;
    font-size: 30px;
    margin: 0;
}

.brand-header p {
    color: #dbeafe;
    font-size: 15px;
    margin: 8px 0 0 0;
}

/* Hero section */
.hero {
    background: white;
    padding: 35px;
    border-radius: 17px;
    border: 1px solid #e3eaf4;
    margin-bottom: 25px;
}

.hero-label {
    color: #2563eb;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.hero h2 {
    font-size: 29px;
    margin-top: 12px;
}

.hero p {
    font-size: 16px;
    line-height: 1.7;
}

/* Feature cards */
.feature-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 23px;
    min-height: 155px;
    margin-bottom: 15px;
}

.feature-icon {
    font-size: 27px;
    margin-bottom: 12px;
}

.feature-card h3 {
    font-size: 18px;
    margin: 0 0 9px 0;
}

.feature-card p {
    font-size: 14px;
    margin: 0;
    line-height: 1.6;
}

/* Buttons */
.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 23px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #1749b0;
    color: white;
    border: none;
}

/* Input fields */
.stTextArea textarea,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 9px;
}

/* Results */
.result-heading {
    background: #eaf1ff;
    border-left: 4px solid #2563eb;
    padding: 14px 18px;
    border-radius: 7px;
    margin-top: 25px;
    margin-bottom: 15px;
    color: #173c78;
    font-weight: 700;
}

/* FIX SIDEBAR TEXT VISIBILITY */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #ffffff !important;
}

/* Sidebar section headings */
[data-testid="stSidebar"] h3 {
    color: #93c5fd !important;
    font-weight: 700 !important;
}

/* Sidebar description text */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #dbeafe !important;
}

/* BRIGHT AND VISIBLE BUTTONS */
.stButton > button {
    background: #2563eb !important;
    color: #ffffff !important;
    border: 1px solid #2563eb !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    min-height: 45px;
}

/* Button hover */
.stButton > button:hover {
    background: #1749b0 !important;
    color: #ffffff !important;
    border: 1px solid #1749b0 !important;
}

/* Button text */
.stButton > button p {
    color: #ffffff !important;
}

/* INPUT BOXES - LIGHT BACKGROUND */
.stTextArea textarea,
.stTextInput input {
    background-color: #ffffff !important;
    color: #172b4d !important;
    border: 1px solid #cbd5e1 !important;
}

/* Input placeholder */
.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #64748b !important;
}

/* SELECT BOX */
.stSelectbox div[data-baseweb="select"] {
    background-color: #ffffff !important;
    color: #172b4d !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #8995a8;
    font-size: 13px;
    padding: 30px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD RESEARCH PAPERS
# --------------------------------------------------

@st.cache_resource
def load_research_data():

    wayback_path = "data/uploads/wayback.SHREYA.pdf"
    federated_path = "data/uploads/shreya s  seminar .pdf"

    wayback_text = load_pdf(wayback_path)
    federated_text = load_pdf(federated_path)

    wayback_chunks = split_text_into_chunks(wayback_text)
    federated_chunks = split_text_into_chunks(federated_text)

    vector_store = create_vector_store(
        wayback_chunks,
        document_id="wayback"
    )

    create_vector_store(
        federated_chunks,
        document_id="federated_learning"
    )

    return vector_store, wayback_text, federated_text


try:
    vector_store, wayback_text, federated_text = load_research_data()
except Exception as error:
    st.error("Unable to load research papers. Please check your PDF files and configuration.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="brand-header">
    <h1>ResearchMate AI</h1>
    <p>Your intelligent workspace for research paper analysis</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# 📚 ResearchMate AI")
st.sidebar.caption("AI RESEARCH ASSISTANT")

st.sidebar.divider()

st.sidebar.markdown("### Workspace")

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Research Analysis",
        "Summarization",
        "Paper Comparison",
        "Answer Verification"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### System Overview")
st.sidebar.caption("Powered by Gemini AI")
st.sidebar.caption("RAG + ChromaDB")
st.sidebar.caption("LangGraph Agent Workflow")

st.sidebar.divider()
st.sidebar.caption("ResearchMate AI | Academic Project")


# --------------------------------------------------
# REUSABLE PAGE HEADER
# --------------------------------------------------

def page_header(title, description):
    st.markdown(f"## {title}")
    st.markdown(description)
    st.divider()


def show_result(title, result):
    st.markdown(
        f'<div class="result-heading">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(result)


# --------------------------------------------------
# HOME DASHBOARD
# --------------------------------------------------

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">YOUR RESEARCH WORKSPACE</div>
        <h2>Welcome to ResearchMate AI</h2>
        <p>
        Explore research papers, generate structured summaries,
        compare methodologies and verify AI-generated answers
        using specialised AI agents and Retrieval-Augmented Generation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Explore your workspace")
    st.write("Choose a tool to get started.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📄</div>
            <h3>Research Analysis</h3>
            <p>Ask questions and discover important information
            from your research papers.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📝</div>
            <h3>Paper Summarization</h3>
            <p>Generate structured summaries covering objectives,
            methodology and findings.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔍</div>
            <h3>Paper Comparison</h3>
            <p>Compare research objectives, methodologies,
            technologies and limitations.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">✓</div>
            <h3>Answer Verification</h3>
            <p>Check whether AI-generated answers are supported
            by the original research paper.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology behind ResearchMate AI")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**Gemini AI**\n\nLanguage model")

    with col2:
        st.info("**ChromaDB**\n\nVector database")

    with col3:
        st.info("**LangGraph**\n\nAgent orchestration")


# --------------------------------------------------
# RESEARCH ANALYSIS
# --------------------------------------------------

elif page == "Research Analysis":

    page_header(
        "Research Analysis",
        "Ask questions and explore information from your research papers."
    )

    selected_paper = st.selectbox(
        "Select a research paper",
        ["WAYBACK", "Federated Learning"]
    )

    question = st.text_area(
        "Your research question",
        placeholder="Example: What is the main objective of this research paper?",
        height=120
    )

    if st.button("Analyse Research Paper", use_container_width=True):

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

            with st.spinner("ResearchMate AI agents are analysing your paper..."):
                result = run_researchmate_workflow(inputs)

            show_result("Research Analysis Result", result)

        else:
            st.warning("Please enter your research question.")


# --------------------------------------------------
# SUMMARIZATION
# --------------------------------------------------

elif page == "Summarization":

    page_header(
        "Research Paper Summarization",
        "Generate a structured summary of your selected research paper."
    )

    selected_paper = st.selectbox(
        "Select a research paper",
        ["WAYBACK", "Federated Learning"],
        key="summary_paper"
    )

    st.info("Your summary will cover the overview, objectives, methodology, findings and conclusion.")

    if st.button("Generate Summary", use_container_width=True):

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

        with st.spinner("Summarization Agent is preparing your summary..."):
            result = run_researchmate_workflow(inputs)

        show_result("Research Paper Summary", result)


# --------------------------------------------------
# PAPER COMPARISON
# --------------------------------------------------

elif page == "Paper Comparison":

    page_header(
        "Paper Comparison",
        "Compare two research papers and understand their similarities and differences."
    )

    st.markdown("### Selected research papers")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Paper 1**\n\nWAYBACK")

    with col2:
        st.info("**Paper 2**\n\nFederated Learning")

    if st.button("Compare Research Papers", use_container_width=True):

        inputs = {
            "question": "Compare these two research papers.",
            "vector_store": vector_store,
            "document_id": "wayback",
            "paper1_text": wayback_text,
            "paper2_text": federated_text,
            "generated_answer": ""
        }

        with st.spinner("Comparison Agent is comparing both papers..."):
            result = run_researchmate_workflow(inputs)

        show_result("Comparative Analysis", result)


# --------------------------------------------------
# ANSWER VERIFICATION
# --------------------------------------------------

elif page == "Answer Verification":

    page_header(
        "Answer Verification",
        "Check whether an AI-generated answer is supported by your original research paper."
    )

    selected_paper = st.selectbox(
        "Select the original research paper",
        ["WAYBACK", "Federated Learning"],
        key="verification_paper"
    )

    answer = st.text_area(
        "AI-generated answer to verify",
        placeholder="Paste the answer you want ResearchMate AI to verify...",
        height=160
    )

    if st.button("Verify Answer", use_container_width=True):

        if answer.strip():

            document_text = (
                wayback_text
                if selected_paper == "WAYBACK"
                else federated_text
            )

            from agents.verification_agent import run_verification_agent

            with st.spinner("Verification Agent is checking your answer..."):
                result = run_verification_agent(
                    document_text,
                    answer
                )

            show_result("Verification Report", result)

        else:
            st.warning("Please enter an answer to verify.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    ResearchMate AI · Intelligent Research Paper Analysis
    <br>
    Powered by Gemini AI, RAG and LangGraph
</div>
""", unsafe_allow_html=True)
