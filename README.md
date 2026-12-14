# ResearchMate AI – Agentic AI Research Paper Analysis System

ResearchMate AI is an AI-powered research paper analysis assistant that uses Retrieval-Augmented Generation (RAG), specialised AI agents, and LangGraph to help users understand and compare research papers.

## Features

- **Research Analysis:** Ask questions about research papers and receive structured answers with page references.
- **Paper Summarization:** Generate concise, structured summaries.
- **Paper Comparison:** Compare research objectives, methodologies, findings, technologies, and limitations.
- **Answer Verification:** Check AI-generated answers against the original research paper.
- **Agent Orchestration:** Use LangGraph to classify requests and route them to specialised agents.
- **Document Retrieval:** Retrieve relevant paper content using vector embeddings and ChromaDB.

## Technologies Used

- Python
- Google Gemini API
- LangChain
- LangGraph
- Retrieval-Augmented Generation (RAG)
- ChromaDB
- Google Generative AI Embeddings
- PyPDF
- Streamlit

## Project Structure

```text
ResearchMateAI/
├── agents/
├── config/
├── data/
│   ├── uploads/
│   └── chroma/
├── rag/
├── tools/
├── utils/
├── app.py
├── streamlit_app.py
├── requirements.txt
├── .env.example
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ResearchMateAI
```

2. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root and add your Google AI Studio API key:

```text
GOOGLE_API_KEY=your_api_key_here
```

5. Place your research paper PDFs inside `data/uploads/` using the filenames expected by the application, or update the file paths in `streamlit_app.py`.

6. Start the application:

```bash
streamlit run streamlit_app.py
```

## How It Works

1. Research paper PDFs are processed and their text is extracted.
2. The extracted text is divided into smaller chunks.
3. Google Generative AI embeddings convert the chunks into vector representations.
4. ChromaDB stores the document chunks and metadata.
5. RAG retrieves relevant information for research questions.
6. LangGraph coordinates the specialised AI agents.
7. Gemini generates research analysis, summaries, comparisons, and verification reports.

## Specialised AI Agents

- Research Analyst Agent
- Summarization Agent
- Comparison Agent
- Verification Agent
- Task Classification Agent

## Note

The system uses AI-generated responses. Verification reports are model-assisted checks against the provided paper and should not be treated as a guarantee of factual correctness. Research analysis and summarization use retrieved document chunks, while paper comparison and answer verification use extracted document text.

## Author

Developed as an academic and portfolio project exploring Agentic AI, RAG, and multi-agent workflows.
