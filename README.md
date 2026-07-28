# AI Document Research Assistant

A local-first AI research assistant that combines web search, Retrieval-Augmented Generation (RAG) over private documents, persistent research planning, and conversational memory.

The project is designed for evidence-oriented research workflows: it can search the public web, retrieve relevant passages from a locally indexed document collection, create structured research plans, and generate research drafts grounded in the available evidence.

## Features

- **Private document RAG** — semantically searches locally indexed documents stored in Qdrant
- **Document ingestion pipeline** — loads and indexes PDF, DOCX, TXT, and Markdown files
- **Web research** — retrieves public search results through DuckDuckGo Search
- **Persistent research plans** — saves research plans as JSON and reloads them during later sessions
- **Conversation memory** — stores chat history locally per session and language
- **Multi-provider LLM support** — works with Google Gemini or DeepSeek
- **Multilingual interface** — Romanian and English interaction modes
- **Source-aware retrieval** — returns document filename, source path, page number, and relevant excerpt when available
- **Deterministic document IDs** — uses content-aware UUID v5 IDs to reduce duplicate vectors during repeated ingestion

## Architecture

```text
Local documents
(PDF, DOCX, TXT, MD)
        |
        v
Document loaders and metadata extraction
        |
        v
Recursive text chunking
        |
        v
Hugging Face embeddings
        |
        v
Qdrant vector database
        |
        v
Semantic retrieval (RAG) <----> Web search
        |
        v
LangChain research agent
        |
        v
Gemini or DeepSeek LLM
        |
        v
Research plans and local chat history
```

## Technology Stack

- **Language:** Python
- **Agent framework:** LangChain
- **Vector database:** Qdrant
- **Embeddings:** Hugging Face Sentence Transformers
- **Default embedding model:** `BAAI/bge-small-en-v1.5`
- **LLM providers:** Google Gemini and DeepSeek
- **Web search:** DuckDuckGo Search (`ddgs`)
- **Document loaders:** PyPDF, DOCX2TXT, TXT, and Markdown loaders
- **Configuration:** `python-dotenv`
- **Persistence:** Local JSON files for chat history and research plans

## Requirements

- Python 3.10 or newer
- A running Qdrant instance
- A Google Gemini API key or a DeepSeek API key
- Internet access for web search and cloud LLM providers

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ai-document-research-assistant.git
cd ai-document-research-assistant
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Qdrant Setup

Start Qdrant locally with Docker:

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

The default Qdrant endpoint used by the project is:

```text
http://localhost:6333
```

## Environment Variables

Create a `.env` file in the project root:

```env
# LLM provider: gemini or deepseek
MODEL_PROVIDER=gemini

# Google Gemini
GOOGLE_API_KEY=your_google_api_key_here

# DeepSeek
DEEPSEEK_API_KEY=your_deepseek_api_key_here

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=research_documents

# Embeddings
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Maximum number of web results per search
WEB_MAX_RESULTS=5
```

Only one LLM API key is required, depending on the selected `MODEL_PROVIDER`.

> Never commit your real `.env` file or API keys to GitHub.

## Add Documents

Place private documents in:

```text
data/documents/
```

Supported formats:

- PDF
- DOCX
- TXT
- Markdown (`.md`)

## Index Documents

Run the ingestion script:

```bash
python ingest.py
```

The ingestion pipeline:

1. Loads supported documents from `data/documents/`
2. Extracts source metadata and computes file hashes
3. Splits content into overlapping text chunks
4. Creates normalized Hugging Face embeddings
5. Creates or updates the Qdrant collection
6. Stores chunks together with document metadata

> If your ingestion file is still named `ingest-2.py`, run `python ingest-2.py` or rename it to `ingest.py`.

## Run the Assistant

Start a new research session:

```bash
python app.py
```

Start a named session:

```bash
python app.py climate-policy
```

At startup, choose the interaction language:

```text
1. Romanian
2. English
```

## Commands

Inside the terminal application:

| Command | Description |
|---|---|
| `plan` | Displays the saved research plan for the active session |
| `clear` | Clears the local conversation history while keeping the research plan |
| `language` | Switches between Romanian and English |
| `exit` | Closes the session |

## Example Prompts

```text
Create a research plan about the impact of AI on knowledge work.
```

```text
Search my local documents for information about vector databases.
```

```text
Compare the information from my documents with recent public web sources.
```

```text
Expand chapter 2 of the saved research plan.
```

```text
Review this draft for unsupported claims and missing sources.
```

## Local Storage

The application creates local storage automatically:

```text
storage/
├── chats/
│   └── <session-id>_<language>.json
└── plans/
    └── <session-id>_<language>.json
```

These files contain local conversation history and research plans. They should generally be excluded from version control.

## Project Structure

```text
ai-document-research-assistant/
├── app.py                 # Research assistant, LLM agent, RAG and web-search tools
├── ingest.py              # Document loading, chunking, embedding and Qdrant indexing
├── data/
│   └── documents/         # Private documents to index, excluded from Git
├── storage/
│   ├── chats/             # Local chat history, excluded from Git
│   └── plans/             # Persistent research plans, excluded from Git
├── .env                   # Local secrets, excluded from Git
├── .env.example           # Environment-variable template
├── .gitignore
├── requirements.txt
└── README.md
```

## Roadmap

- Add document-level metadata filtering
- Add hybrid search with keyword and vector retrieval
- Add re-ranking for retrieved passages
- Support additional file formats
- Add citation formatting and export options
- Add evaluation metrics for retrieval quality
- Add Docker Compose for reproducible local deployment
- Add a web interface

## License

This project is available under the MIT License.
