# 🐿️ Squirrel AI Studio

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://squirrel-chatbot-34c2dywc8g6qumpqqygnap.streamlit.app/)

An all-in-one, stateful conversational AI assistant built with **LangGraph**, **Streamlit**, **Groq**, and **SQLite** checkpointing. Squirrel AI Studio supports multi-thread conversations, document-based PDF RAG, web and YouTube research tools, live stock quotes, arithmetic calculations, and AI image generation.

## 📸 Preview
![Home Screen](assets/Home.png)
![Available Tools](assets/Tools.png)

🔗 **Live Demo:** [https://squirrel-chatbot-34c2dywc8g6qumpqqygnap.streamlit.app/](https://squirrel-chatbot-34c2dywc8g6qumpqqygnap.streamlit.app/)

---

## ✨ Features

- **Multi-Thread Chat with Memory:** Persistent conversation threads and auto-generated titles powered by LangGraph's `SqliteSaver` (`chatbot.db`), with **private per-session conversation lists** so visitors don't see each other's chats.
- **PDF RAG (Cached FAISS):** Upload any PDF, chunk and embed it locally with `sentence-transformers/all-MiniLM-L6-v2`, and cache the FAISS vector store by MD5 hash for instant reloads.
- **YouTube Summarizer:** Extracts and summarizes transcripts directly from YouTube links (`watch`, `youtu.be`, and `shorts`).
- **Live Web & Wikipedia Research:** Real-time web search via DuckDuckGo and quick encyclopedia lookups via Wikipedia.
- **AI Image Generation (with Fallback):** Uses **Hugging Face `InferenceClient`** (`black-forest-labs/FLUX.1-schnell`) as the primary generator, with an automatic fallback to **Pollinations.ai** (including retry logic) and one-click download.
- **Stock Quotes & Calculator:** Real-time stock price lookups via Alpha Vantage and accurate arithmetic operations.
- **Custom Streaming UI & Error Handling:** Controlled response streaming with live tool-status indicators, 2×2 starter prompt cards, and graceful warnings for API rate limits.

---

## 🛠️ Tech Stack

- **UI:** Streamlit
- **Orchestration:** LangGraph & LangChain
- **LLM:** Groq (`openai/gpt-oss-120b` via `langchain-groq`)
- **Embeddings & Vector Store:** Hugging Face (`all-MiniLM-L6-v2`) & FAISS (`faiss-cpu`)
- **Image Generation:** Hugging Face `InferenceClient` (`FLUX.1-schnell`) + Pollinations.ai fallback
- **Persistence:** SQLite (`langgraph-checkpoint-sqlite`)
- **Tools:** DuckDuckGo Search, Wikipedia, YouTube Transcript API, Alpha Vantage

---

## 📂 Project Structure

```text
├── streamlit_final_frontend.py   # Streamlit UI, sidebar, chat history & streaming
├── langgraph_final_backend.py    # LangGraph agent, tools, FAISS RAG & SQLite checkpointer
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes secrets, databases, caches & generated images
└── README.md                     # Project documentation