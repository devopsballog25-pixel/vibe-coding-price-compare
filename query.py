"""RAG query against the pricing chroma store using llama_index + litellm + ollama."""
import os

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.litellm import LiteLLM
from llama_index.vector_stores.chroma import ChromaVectorStore

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./data/chroma")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
QUERY_MODEL = os.environ.get("QUERY_MODEL", "llama3.1:8b")
COLLECTION_NAME = "pricing"

SOURCE_SCORE_THRESHOLD = 0.3


def get_query_engine():
    llm = LiteLLM(
        model=f"ollama/{QUERY_MODEL}",
        api_base=OLLAMA_BASE_URL,
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return None, "No pricing data loaded. Click Refresh to scrape the pricing pages."

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
    engine = index.as_query_engine(llm=llm, similarity_top_k=5)
    return engine, None


def ask(question: str) -> dict:
    """
    Query the pricing knowledge base.
    Returns {answer, sources} or {error}.
    """
    engine, err = get_query_engine()
    if err:
        return {"answer": err, "sources": []}

    if not question or not question.strip():
        return {"answer": "Please enter a question.", "sources": []}

    try:
        response = engine.query(question)
        answer = str(response).strip()

        sources = []
        if hasattr(response, "source_nodes"):
            seen = set()
            for node in response.source_nodes:
                if node.score is not None and node.score < SOURCE_SCORE_THRESHOLD:
                    continue
                tool_name = node.metadata.get("tool_name")
                if tool_name and tool_name not in seen:
                    seen.add(tool_name)
                    sources.append(tool_name)

        return {"answer": answer, "sources": sources}

    except Exception as exc:
        return {"answer": f"Query failed: {exc}", "sources": []}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Which tool has a free plan?"
    print(f"\nQuestion: {q}\n")
    result = ask(q)
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result['sources']}")
