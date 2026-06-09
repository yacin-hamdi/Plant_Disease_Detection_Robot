"""
RAG retriever — embeds user query and fetches top K chunks from ChromaDB
"""

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY")
CHROMA_PATH    = r"C:\Users\mouhmed\barry\chroma_db"

class PlantRAG:
    def __init__(self, top_k: int = 10):
        print("🔍 Loading RAG retriever...")
        self.embeddings = NVIDIAEmbeddings(
            model="nvidia/llama-nemotron-embed-1b-v2",
            api_key=NVIDIA_API_KEY,
            truncate="END"
        )
        self.vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=self.embeddings,
            collection_name="plant_diseases"
        )
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )
        print(f"✅ RAG retriever ready — top_k={top_k}")

    def retrieve(self, query: str) -> str:
        """Embed query, fetch top K chunks, return as single string."""
        docs = self.retriever.invoke(query)
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    def retrieve_with_scores(self, query: str) -> list:
        """Same but returns list of (content, score, metadata) for debugging."""
        results = self.vectorstore.similarity_search_with_score(query, k=self.retriever.search_kwargs["k"])
        return [
            {
                "content":  doc.page_content,
                "score":    round(float(score), 4),
                "metadata": doc.metadata
            }
            for doc, score in results
        ]


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rag = PlantRAG(top_k=10)

    query = "apple scab cure and prevention"
    print(f"\n🔎 Query: {query}\n")

    results = rag.retrieve_with_scores(query)
    for i, r in enumerate(results):
        print(f"── Result {i+1} (score: {r['score']}) ──")
        print(f"   Source: {r['metadata'].get('source', 'unknown')}")
        print(f"   {r['content'][:120].strip()}")
        print()