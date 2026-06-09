"""
Run once to build the ChromaDB vector store from markdown files
Usage: python vector_and_store.py
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY")
DOCS_PATH      = r"C:\Users\mouhmed\barry\documents"
CHROMA_PATH    = r"C:\Users\mouhmed\barry\chroma_db"

def build_index():
    # ── 1. Load all .md files manually ──
    print("📄 Loading markdown files...")
    md_files = [f for f in os.listdir(DOCS_PATH) if f.endswith(".md")]
    print(f"   → found {len(md_files)} files: {md_files}")

    all_documents = []
    for filename in md_files:
        path = os.path.join(DOCS_PATH, filename)
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        all_documents.extend(docs)

    print(f"   → {len(all_documents)} documents loaded")

    # ── 2. Split by markdown headers ──
    print("✂️  Splitting by markdown headers...")
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#",   "h1"),
            ("##",  "h2"),
            ("###", "h3"),
        ],
        strip_headers=False
    )

    chunks = []
    for doc in all_documents:
        splits = splitter.split_text(doc.page_content)
        for split in splits:
            split.metadata.update(doc.metadata)
        chunks.extend(splits)

    print(f"   → {len(chunks)} chunks created")
    for i, chunk in enumerate(chunks):
        print(f"   chunk {i}: {chunk.page_content[:80].strip()!r}")

    # ── 3. Embed with NVIDIA NIM ──
    print("🔢 Embedding with NVIDIA NIM...")
    embeddings = NVIDIAEmbeddings(
        model="nvidia/llama-nemotron-embed-1b-v2",
        api_key=NVIDIA_API_KEY,
        truncate="END"
    )

    # ── 4. Store in ChromaDB ──
    print("💾 Storing in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name="plant_diseases"
    )
    vectorstore.persist()

    print(f"✅ Done — {vectorstore._collection.count()} vectors stored in {CHROMA_PATH}")

if __name__ == "__main__":
    build_index()