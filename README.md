# Vibe Coding Price Compare

[![Verified on repoverifier.dev](https://repoverifier.dev/badge/web-intelligence-agent-stack)](https://repoverifier.dev/solutions/web-intelligence-agent-stack)

Compare pricing for Cursor, Windsurf, GitHub Copilot, Codeium, and Tabnine — locally, with no API keys.

## What it does

- Scrapes the live pricing pages of 5 vibe coding tools using ScrapeGraphAI + Playwright
- Embeds the extracted pricing data into a local ChromaDB vector store
- Answers natural-language questions about pricing via RAG (llama_index + litellm + Ollama)
- Provides a dark-themed web UI with real-time scraping progress

## Requirements

- Python 3.12+
- [Ollama](https://ollama.ai) running locally with `llama3.1:8b` and `nomic-embed-text` pulled
- Playwright's Chromium browser (installed via `playwright install chromium`)

## Quick start

```bash
# 1. Pull required Ollama models
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 2. Clone and set up
git clone https://github.com/devopsballog25-pixel/vibe-coding-price-compare
cd vibe-coding-price-compare

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium

# 3. Start the server
python app.py

# 4. Open http://localhost:5002 in your browser
```

## Usage

1. Open `http://localhost:5002`
2. Click **Refresh pricing data** to scrape all 5 tools (takes 2–5 min)
3. Watch the per-tool status cards update in real time
4. Ask questions in the **Ask** box, for example:
   - *Which tool has a free plan?*
   - *What is Cursor's cheapest paid plan?*
   - *Which tool is best for teams?*

## Stack

| Layer | Technology |
|---|---|
| Scraping | [ScrapeGraphAI](https://github.com/ScrapeGraphAI/Scrapegraph-ai) 2.1.1 + Playwright |
| LLM | Ollama `llama3.1:8b` (local, no API key) |
| Embeddings | `BAAI/bge-small-en-v1.5` via HuggingFace |
| Vector store | ChromaDB (local persistent) |
| RAG | llama_index + LiteLLM |
| Backend | Flask 3.1 |
| Frontend | Vanilla HTML/CSS/JS |

## Environment variables

All variables are optional — defaults shown below.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL |
| `SCRAPE_MODEL` | `ollama/llama3.1:8b` | Model used for page extraction |
| `EMBED_MODEL` | `ollama/nomic-embed-text` | Model used for embeddings |
| `QUERY_MODEL` | `llama3.1:8b` | Model used for RAG queries |
| `SCRAPED_PATH` | `./data/scraped` | Directory for raw scraped JSON files |
| `CHROMA_PATH` | `./data/chroma` | Directory for ChromaDB persistence |

## Running components individually

```bash
# Scrape a single tool
python scraper.py cursor          # or windsurf, github_copilot, codeium, tabnine

# Re-ingest scraped files into ChromaDB
python ingest.py

# Ask a question from the CLI
python query.py "Which tool is cheapest for a solo developer?"
```

## Tools covered

| Tool | Pricing page |
|---|---|
| Cursor | cursor.com/pricing |
| Windsurf | windsurf.com/pricing |
| GitHub Copilot | docs.github.com (plans page) |
| Codeium | codeium.com/pricing |
| Tabnine | tabnine.com/pricing |

## Built on

[Web Intelligence Agent Stack](https://repoverifier.dev/solutions/web-intelligence-agent-stack) — verified at [repoverifier.dev](https://repoverifier.dev)
