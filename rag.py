import os
import sys
import re
import pickle
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi
import pdfplumber
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────

DOCS_DIR    = "docs"            # folder containing your PDF and/or MD files
DB_DIR      = "chroma_db"       # where the vector store is saved on disk
BM25_PATH   = "bm25_index.pkl"  # where the BM25 index is saved on disk
EMBED_MODEL = "nomic-embed-text"
TOP_K       = 6                 # chunks to retrieve per method (semantic + BM25)

# ── Switch between OpenRouter and local Ollama ────────────────────────────────

USE_OPENROUTER = False          # set to True to use OpenRouter instead

# OpenRouter settings (API key loaded from .env)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL   = "google/gemma-3-12b-it:free"

# Local Ollama settings
OLLAMA_URL   = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"


# ── Prompt ───────────────────────────────────────────────────────────────────

PROMPT = PromptTemplate.from_template("""
You are a helpful assistant for Subaru Forester owner manuals and troubleshooting guides.
Answer the question using ONLY the context provided below.
Words in the context may be squished together without spaces (e.g. "Highbeamheadlight" means "High beam headlight", "BulbNo" means "Bulb No").
Treat squished words as if they have proper spacing when matching them to the question.
If you see a table with items and values, extract the relevant row and return the value.
If the answer is not found in the context after careful reading, say "I couldn't find that in the manual."
Always mention the page number or section if it appears in the context.

Context:
{context}

Question: {question}

Answer:""")


# ── Build LLM ─────────────────────────────────────────────────────────────────

def build_llm():
    if USE_OPENROUTER:
        if not OPENROUTER_API_KEY:
            sys.exit("Error: OPENROUTER_API_KEY is not set. Add it to your .env file.")
        print(f"Using OpenRouter: {OPENROUTER_MODEL}")
        return ChatOpenAI(
            model=OPENROUTER_MODEL,
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1"
        )
    else:
        print(f"Using local Ollama: {OLLAMA_MODEL}")
        return OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_URL)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def fix_spacing(text: str) -> str:
    result = []
    for token in text.split(' '):
        if any(c.isdigit() for c in token) or token.isupper():
            result.append(token)
        else:
            result.append(re.sub(r'([a-z])([A-Z])', r'\1 \2', token))
    return ' '.join(result)


# ── Load markdown file ────────────────────────────────────────────────────────

def load_markdown(filepath: str, filename: str) -> list[Document]:
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    # strip image references
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "]
    )

    docs = []
    chunks = splitter.create_documents([text])
    for i, chunk in enumerate(chunks):
        docs.append(Document(
            page_content=chunk.page_content,
            metadata={"source_file": filename, "page": i + 1, "type": "markdown"}
        ))
    return docs


# ── Load PDF file ─────────────────────────────────────────────────────────────

def load_pdf(filepath: str, filename: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", " "]
    )

    docs = []
    with pdfplumber.open(filepath) as f:
        for i, page in enumerate(f.pages):
            words = page.extract_words(
                x_tolerance=3,
                y_tolerance=3,
                keep_blank_chars=False,
                use_text_flow=True
            )
            if not words:
                continue

            lines = {}
            for word in words:
                y = round(word["top"] / 5) * 5
                if y not in lines:
                    lines[y] = []
                lines[y].append(word["text"])

            text = "\n".join(" ".join(lines[y]) for y in sorted(lines.keys()))
            text = fix_spacing(text)

            if not text.strip():
                continue

            doc = Document(
                page_content=text,
                metadata={"source_file": filename, "page": i + 1, "type": "pdf"}
            )

            chunks = splitter.split_documents([doc]) if len(text) > 2000 else [doc]
            docs.extend(chunks)

    return docs


# ── Ingest all files ──────────────────────────────────────────────────────────

def ingest():
    all_files = os.listdir(DOCS_DIR)
    pdf_files = [f for f in all_files if f.endswith(".pdf")]
    md_files  = [f for f in all_files if f.endswith(".md") or f.endswith(".txt")]

    if not pdf_files and not md_files:
        print(f"No PDF or Markdown files found in '{DOCS_DIR}/' folder.")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF(s) and {len(md_files)} Markdown/text file(s).")
    print("Loading and chunking documents...")

    all_docs = []

    for filename in md_files:
        print(f"  Loading markdown: {filename}")
        docs = load_markdown(os.path.join(DOCS_DIR, filename), filename)
        all_docs.extend(docs)
        print(f"    → {len(docs)} chunks")

    for filename in pdf_files:
        print(f"  Loading PDF: {filename}")
        docs = load_pdf(os.path.join(DOCS_DIR, filename), filename)
        all_docs.extend(docs)
        print(f"    → {len(docs)} chunks")

    print(f"\nTotal chunks: {len(all_docs)}")

    # build BM25 index
    print("Building BM25 keyword index...")
    tokenized = [doc.page_content.lower().split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_PATH, "wb") as f:
        pickle.dump((bm25, all_docs), f)
    print(f"BM25 index saved to '{BM25_PATH}'.")

    # build semantic vector store
    print("Embedding and saving to vector store (this may take a minute)...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    db = Chroma.from_documents(all_docs, embeddings, persist_directory=DB_DIR)
    print(f"Done. Vector store saved to '{DB_DIR}/'.\n")
    return db, bm25, all_docs


# ── Load existing indexes ─────────────────────────────────────────────────────

def load_db():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    with open(BM25_PATH, "rb") as f:
        bm25, all_docs = pickle.load(f)
    return db, bm25, all_docs


# ── Hybrid retrieval ──────────────────────────────────────────────────────────

def hybrid_retrieve(db, bm25, all_docs, question: str) -> list[Document]:
    # semantic search
    semantic_docs = db.similarity_search(question, k=TOP_K)

    # BM25 keyword search
    tokens = question.lower().split()
    scores = bm25.get_scores(tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
    bm25_docs = [all_docs[i] for i in top_indices]

    # combine and deduplicate
    seen = set()
    combined = []
    for doc in semantic_docs + bm25_docs:
        key = (doc.metadata.get("source_file"), doc.metadata.get("page"), doc.page_content[:50])
        if key not in seen:
            seen.add(key)
            combined.append(doc)

    return combined


# ── Ask a question ────────────────────────────────────────────────────────────

def ask(db, bm25, all_docs, question: str):
    docs = hybrid_retrieve(db, bm25, all_docs, question)

    if not docs:
        print("No relevant chunks found.")
        return

    context = "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source_file','?')}, "
        f"Page {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs
    )

    llm    = build_llm()
    prompt = PROMPT.format(context=context, question=question)

    if USE_OPENROUTER:
        answer = llm.invoke(prompt).content
    else:
        answer = llm.invoke(prompt)

    print(f"\nAnswer:\n{answer}\n")

    print("--- Sources used ---")
    for d in docs:
        print(f"  {d.metadata.get('source_file','?')}  "
              f"p.{d.metadata.get('page','?')}  "
              f"[{d.metadata.get('type','?')}]")
    print()


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(DB_DIR) or not os.path.exists(BM25_PATH):
        db, bm25, all_docs = ingest()
    else:
        print(f"Indexes found. Loading...")
        db, bm25, all_docs = load_db()
        print("Ready.\n")

    print("Subaru Forester Manual Assistant")
    print(f"Mode: {'OpenRouter (' + OPENROUTER_MODEL + ')' if USE_OPENROUTER else 'Local Ollama (' + OLLAMA_MODEL + ')'}")
    print("Type your question, or 're-ingest' to reload PDFs, or 'quit' to exit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() == "quit":
            print("Goodbye.")
            break
        if question.lower() == "re-ingest":
            import shutil
            shutil.rmtree(DB_DIR, ignore_errors=True)
            if os.path.exists(BM25_PATH):
                os.remove(BM25_PATH)
            db, bm25, all_docs = ingest()
            continue

        ask(db, bm25, all_docs, question)


if __name__ == "__main__":
    main()