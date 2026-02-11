import os

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda,
)


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(BASE_DIR, "data", "processed", "chroma_db")

os.makedirs(CHROMA_DIR, exist_ok=True)


# -----------------------------
# Sample documents
# -----------------------------
docs = [
    Document(
        page_content="Attendance must be at least 75% to be eligible for the final exam.",
        metadata={"source": "syllabus.pdf", "page": 2, "section": "Attendance"},
    ),
    Document(
        page_content="Final exam is worth 60 marks. Internal assessment is worth 40 marks.",
        metadata={"source": "syllabus.pdf", "page": 4, "section": "Assessment"},
    ),
    Document(
        page_content="Late submissions may receive a penalty unless documented medical reasons are provided.",
        metadata={"source": "policy.pdf", "page": 1, "section": "Late Policy"},
    ),
]


# -----------------------------
# Build vector store (LOCAL embeddings)
# -----------------------------
print("Creating embeddings + vector store...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory=CHROMA_DIR,
)


# -----------------------------
# Retriever
# -----------------------------
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# -----------------------------
# Format docs into context
# -----------------------------
def format_docs(docs):
    lines = []

    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "NA")
        section = d.metadata.get("section", "NA")

        lines.append(
            f"[Source: {src} | Page: {page} | Section: {section}]\n"
            f"{d.page_content}"
        )

    return "\n\n".join(lines)


# -----------------------------
# Simple local "LLM" placeholder
# -----------------------------
def simple_llm_fn(inputs: dict):
    context = inputs["context"]
    question = inputs["question"]

    return (
        "ANSWER (from retrieved context):\n"
        f"{context}\n\n"
        f"QUESTION:\n{question}"
    )


simple_llm = RunnableLambda(simple_llm_fn)


# -----------------------------
# Build RAG chain
# -----------------------------
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | simple_llm
)


# -----------------------------
# Run query
# -----------------------------
question = "How many marks is the final exam worth?"

print("\nQUESTION:")
print(question)

print("\nANSWER:\n")

answer = rag_chain.invoke(question)
print(answer)
