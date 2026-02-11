import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(BASE_DIR, "data", "processed", "chroma_db")


# -----------------------------
# Load vector store + retriever
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embedding_model,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# -----------------------------
# Load local LLM (HuggingFace)
# -----------------------------
MODEL_NAME = "distilgpt2"

print("Loading local LLM...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=120,
    temperature=0.7,
)


# -----------------------------
# Conversation memory
# -----------------------------
chat_history = []  # list of {"role": "user"/"assistant", "content": str}


def history_to_text(history, max_turns=6):
    recent = history[-max_turns:]
    lines = []

    for msg in recent:
        lines.append(f"{msg['role'].upper()}: {msg['content']}")

    return "\n".join(lines)


# -----------------------------
# Format retrieved docs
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
# RAG + Memory + Local LLM
# -----------------------------
def rag_chat_fn(user_question: str):
    # Retrieve documents
    docs = retriever.invoke(user_question)
    context = format_docs(docs)

    # Build prompt
    history_text = history_to_text(chat_history)

    prompt = f"""
You are a helpful assistant.

CHAT HISTORY:
{history_text}

CONTEXT:
{context}

QUESTION:
{user_question}

ANSWER (use only the context; if not found say "I don't know"):
"""

    # Generate answer
    output = generator(prompt)[0]["generated_text"]

    # Extract only new answer
    answer = output.split("ANSWER")[-1].strip()

    # Save to memory
    chat_history.append({"role": "user", "content": user_question})
    chat_history.append({"role": "assistant", "content": answer})

    return answer


rag_chatbot = RunnableLambda(rag_chat_fn)


# -----------------------------
# Chat loop
# -----------------------------
print("\n📘 RAG Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye 👋")
        break

    response = rag_chatbot.invoke(user_input)
    print("\nBot:", response, "\n")
