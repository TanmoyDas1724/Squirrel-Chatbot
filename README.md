# 🐿️ Squirrel AI Studio

An all-in-one, stateful conversational AI assistant built with **LangGraph**, **Streamlit**, **Groq**, and **SQLite** checkpointing. Squirrel AI Studio supports multi-thread persistent conversations, document-based RAG, web/YouTube research tools, live stock quotes, arithmetic calculations, and AI image generation.

---

## ✨ Features

- **Multi-Thread Chat with Memory:** Persistent conversation history and auto-generated thread titles powered by LangGraph's `SqliteSaver` (`chatbot.db`).
- **PDF RAG (Cached FAISS):** Upload any PDF, chunk and embed it locally with `sentence-transformers/all-MiniLM-L6-v2`, and cache the FAISS vector store by MD5 hash for instant reloads.
- **YouTube Summarizer:** Extracts and summarizes transcripts directly from YouTube links (`watch`, `youtu.be`, and `shorts`).
- **Live Web & Wikipedia Research:** Real-time web search via DuckDuckGo and quick encyclopedia lookups via Wikipedia.
- **Image Generation:** Free text-to-image generation using Pollinations.ai with inline display and one-click download.
- **Stock Quotes & Calculator:** Real-time stock price lookups via Alpha Vantage and accurate arithmetic operations.
- **Custom Streaming UI:** Controlled response streaming with live tool-status indicators and starter prompt cards.

---

## 🛠️ Tech Stack

- **UI:** Streamlit
- **Orchestration:** LangGraph & LangChain
- **LLM:** Groq (`openai/gpt-oss-120b` via `langchain-groq`)
- **Embeddings & Vector Store:** Hugging Face (`all-MiniLM-L6-v2`) & FAISS (`faiss-cpu`)
- **Persistence:** SQLite (`langgraph-checkpoint-sqlite`)
- **Tools:** DuckDuckGo Search, Wikipedia, YouTube Transcript API, Alpha Vantage, Pollinations.ai

---

## 📂 Project Structure

```text
├── streamlit_final_frontend.py   # Streamlit UI, sidebar, chat history & streaming
├── langgraph_final_backend.py    # LangGraph agent, tools, FAISS RAG & SQLite checkpointer
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes secrets, databases, caches & generated images
└── README.md                     # Project documentation