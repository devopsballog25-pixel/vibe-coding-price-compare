"""Ingest scraped JSON files into ChromaDB via llama_index."""
import json
import os
from pathlib import Path

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

SCRAPED_DIR = Path(os.environ.get("SCRAPED_PATH", "./data/scraped"))
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./data/chroma")
COLLECTION_NAME = "pricing"


def _payload_to_text(payload: dict) -> str:
    """Convert a scraped JSON payload to a natural-language text blob for embedding."""
    tool = payload["tool_name"]
    url = payload["url"]
    data = payload.get("data") or {}
    plans = data.get("plans", [])
    notes = data.get("notes") or ""

    lines = [f"Tool: {tool}", f"Pricing page: {url}", ""]
    for plan in plans:
        name = plan.get("name", "Unknown")
        price_m = plan.get("price_monthly") or "N/A"
        price_a = plan.get("price_annual") or "N/A"
        free = "Yes" if plan.get("is_free") else "No"
        target = plan.get("target") or "N/A"
        features = plan.get("key_features") or []

        lines.append(f"Plan: {name}")
        lines.append(f"  Price (monthly): {price_m}")
        lines.append(f"  Price (annual): {price_a}")
        lines.append(f"  Free plan: {free}")
        lines.append(f"  Target users: {target}")
        if features:
            lines.append(f"  Key features: {', '.join(features)}")
        lines.append("")

    if notes:
        lines.append(f"Notes: {notes}")

    return "\n".join(lines)


def ingest(scraped_dir: str | None = None, chroma_path: str | None = None) -> int:
    """
    Wipe the pricing collection and re-ingest all scraped JSONs.
    Returns the number of documents successfully ingested.
    """
    scraped_path = Path(scraped_dir or SCRAPED_DIR)
    chroma_store = chroma_path or CHROMA_PATH

    json_files = sorted(scraped_path.glob("*.json"))
    if not json_files:
        print("No scraped files found in", scraped_path)
        return 0

    # Wipe + recreate the chroma collection on every ingest
    client = chromadb.PersistentClient(path=chroma_store)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    documents = []
    for json_file in json_files:
        try:
            payload = json.loads(json_file.read_text())
        except Exception as e:
            print(f"  Skip {json_file.name}: JSON parse error — {e}")
            continue

        if payload.get("error") or not payload.get("data"):
            print(f"  Skip {payload.get('tool_slug', json_file.stem)}: scrape error, no data")
            continue

        if not payload["data"].get("plans"):
            print(f"  Skip {payload.get('tool_slug', json_file.stem)}: no pricing plans extracted")
            continue

        text = _payload_to_text(payload)
        doc = Document(
            text=text,
            metadata={
                "tool_name": payload["tool_name"],
                "tool_slug": payload["tool_slug"],
                "url": payload["url"],
                "scraped_at": payload.get("scraped_at", ""),
            },
        )
        documents.append(doc)
        print(f"  {payload['tool_name']}: {len(payload['data'].get('plans', []))} plans ingested")

    if documents:
        VectorStoreIndex.from_documents(documents, storage_context=storage_context)

    print(f"Ingested {len(documents)} tools into chroma at {chroma_store}")
    return len(documents)


if __name__ == "__main__":
    count = ingest()
    print(f"Done — {count} tools in chroma")
