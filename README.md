# Week 19 Mini Project — LoRA + LangChain + RAG Chatbot

This project demonstrates modern LLM system design techniques:

- Parameter-Efficient Fine-Tuning (PEFT) using LoRA
- Reloading LoRA adapters for inference
- Retrieval-Augmented Generation (RAG) using Chroma
- Local embeddings with SentenceTransformers
- A chatbot with conversation memory
- Fully offline execution (no paid APIs)

---

## 📂 Project Structure

week19-lora-langchain/
│
├── notebooks/
│ └── week19_lora_langchain.ipynb # Final report notebook
│
├── src/
│ ├── lora_train.py # Train LoRA adapters
│ ├── lora_infer.py # Reload adapters & generate
│ ├── rag_basic.py # Basic RAG pipeline
│ ├── rag_chatbot.py # RAG chatbot with memory
│ └── utils/
│
├── data/
│ ├── raw/
│ └── processed/
│ └── chroma_db/ # Vector store
│
├── models/
│ └── lora_adapters/ # Saved LoRA adapters
│
├── requirements.txt
├── README.md
└── .gitignore

🔥 Running the Project
▶️ Train LoRA Adapters
python src/lora_train.py


Saves adapters to:

models/lora_adapters/

▶️ Reload Adapters & Generate
python src/lora_infer.py

▶️ Run Basic RAG Pipeline
python src/rag_basic.py

▶️ Start RAG Chatbot
python src/rag_chatbot.py


Ask questions like:

How many marks is the final exam worth?
What about attendance?
What is the late submission policy?


Exit with:

exit

📊 Comparison — Full Fine-Tuning vs LoRA vs RAG
Method	What Updates	Cost	Best For	Storage
Full Fine-Tuning	All weights	Very High	Maximum accuracy	Huge checkpoints
LoRA (PEFT)	Adapter layers only	Low	Style / task adaptation	MB-scale
RAG	Documents	Medium	Knowledge-based QA	Vector DB
🧠 What This Project Demonstrates

How LoRA drastically reduces training cost

How adapters are saved and reused

How RAG grounds answers in documents

How memory enables multi-turn conversations

How to design reproducible LLM pipelines

📌 Notes

Models are downloaded from HuggingFace.

No paid APIs are required.

Works fully on CPU.