# Suriya's Career Profile Assistant

Suriya's Career Profile Assistant is a Streamlit-based app that helps interviewers and others learn about Suriya's career. It retrieves relevant passages from Suriya's resume in a Qdrant collection, uses Groq through LangGraph, and returns answers with numbered source citations.

## Features

- Chat interface with conversation memory
- Structure-aware, section-based chunking that preserves heading context and metadata while splitting oversized content to fit token limits
- Vector retrieval with FastEmbed
- Qdrant document storage
- LangGraph query rewriting and retrieval grading
- Source passages and similarity scores
- Suggested example questions

## Project Structure

```text
main.py                        Streamlit chat interface
rag_agent.py                   RAG agent and LangGraph workflow
requirements.txt               Python dependencies
data_ingestion/
  ingest.py                    Example PDF ingestion script
  qdrant_ingest.py             PDF ingestion and search utilities
  structure_chunker.py         Structure-aware document chunking
  upload_chunks.py             Upload existing chunks to Qdrant
```

## Prerequisites

- Python 3.10 or later
- A Groq API key
- A Qdrant Cloud instance or local Qdrant server
- A PDF, Markdown, or text document to ingest

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the application dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For PDF ingestion, install the optional document-processing dependencies:

```powershell
python -m pip install pymupdf4llm tiktoken pypdf
```

Docling can be used for higher-quality PDF parsing:

```powershell
python -m pip install docling
```

## Configuration

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=https://your-qdrant-host:6333
QDRANT_API_KEY=your_qdrant_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

`QDRANT_API_KEY` is only required for authenticated Qdrant deployments. `GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`.

## Ingest a Document

The default collection is `doc_info`, and the embedding model is `BAAI/bge-small-en-v1.5`.

### Using `qdrant_ingest.py`

Update the PDF path and run:

```powershell
python -c "from data_ingestion.qdrant_ingest import ingest_pdf; print(ingest_pdf(r'C:\path\to\document.pdf'))"
```

The ingestion module:

- Extracts PDF content
- Groups content by document structure (headings, paragraphs, lists, and tables) and includes heading context in each chunk
- Splits oversized content to fit token limits while keeping section boundaries and metadata
- Attaches page and section metadata
- Creates the Qdrant collection when needed
- Replaces existing chunks from the same source file

To test retrieval:

```powershell
python -c "from data_ingestion.qdrant_ingest import search; print(search('What is this document about?', k=5))"
```

## Run the Streamlit Application

Start the chat interface from the project root:

```powershell
python -m streamlit run main.py
```

Open the local URL shown in the terminal, typically `http://localhost:8501`.

## How It Works

1. The application sends a question to `rag_agent.py`.
2. LangGraph rewrites the question as a standalone search query when needed.
3. FastEmbed converts the query into a 384-dimensional vector.
4. Qdrant retrieves the configured number of matching passages.
5. The agent grades whether the passages are relevant.
6. Groq generates an answer using only the relevant context.
7. Streamlit displays the answer and numbered source citations.

## Troubleshooting

- **Missing API key:** Confirm `GROQ_API_KEY` exists in `.env`.
- **Missing Qdrant URL:** Set `QDRANT_URL` to a Qdrant Cloud endpoint or local server URL.
- **Collection not found:** Ingest a document before starting the chat application.
- **No text extracted:** The PDF may be scanned and require OCR.
- **Weak or missing answers:** Lower `MIN_SCORE` or increase `TOP_K` in `rag_agent.py`.
