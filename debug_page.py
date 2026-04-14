from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

DB_DIR      = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL  = "http://localhost:11434"

embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

results = db.similarity_search("high beam headlight bulb number", k=10)
print("\n=== Top 10 retrieved chunks ===")
for doc in results:
    print(f"--- {doc.metadata.get('source_file','?')} p.{doc.metadata.get('page','?')} [{doc.metadata.get('type','?')}] ---")
    print(doc.page_content[:300])
    print()

results = db.similarity_search("HB3 bulb chart specifications", k=10)
print("\n=== Searching for HB3 ===")
for doc in results:
    if 'HB3' in doc.page_content:
        print(f"--- {doc.metadata} ---")
        print(doc.page_content[:400])
        print()

# also try direct similarity to the exact text
results2 = db.similarity_search("1) High beam headlight 12V-60W HB3", k=5)
print("\n=== Exact text search ===")
for doc in results2:
    print(f"--- {doc.metadata} ---")
    print(doc.page_content[:400])
    print()