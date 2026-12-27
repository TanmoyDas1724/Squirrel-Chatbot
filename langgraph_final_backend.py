from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import tempfile
import time
import urllib.parse
from typing import Annotated, Any, Dict, Optional, TypedDict

import requests
import torch
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from youtube_transcript_api import YouTubeTranscriptApi

# -------------------
# 0. Environment & Secrets
# -------------------
load_dotenv()

try:
    import streamlit as st

    for key in [
        "GROQ_API_KEY",
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "HF_API_KEY",
    ]:
        if key not in os.environ and key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

# Ensure folders exist
os.makedirs("generated_images", exist_ok=True)
os.makedirs("faiss_cache", exist_ok=True)

# -------------------
# 1. LLM + Embeddings
# -------------------
llm = ChatGroq(model="openai/gpt-oss-120b")

device = "cuda" if torch.cuda.is_available() else "cpu"
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": device},
    encode_kwargs={"batch_size": 64, "normalize_embeddings": True},
)

# -------------------
# 2. PDF Retriever Store (per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and str(thread_id) in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[str(thread_id)]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build or load a cached FAISS retriever for the uploaded PDF and store it for the thread.
    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    file_hash = hashlib.md5(file_bytes).hexdigest()
    cache_dir = os.path.join("faiss_cache", file_hash)

    # 1. Load instantly from disk if this exact PDF was indexed before
    if os.path.exists(cache_dir):
        vector_store = FAISS.load_local(
            cache_dir, embeddings, allow_dangerous_deserialization=True
        )
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 2}
        )
        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or file_hash,
            "documents": "cached",
            "chunks": vector_store.index.ntotal,
        }
        return _THREAD_METADATA[str(thread_id)]

    # 2. Otherwise parse with PyMuPDF, chunk, embed, and cache to disk
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(cache_dir)

        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 2}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return _THREAD_METADATA[str(thread_id)]
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


# -------------------
# 3. Tools
# -------------------
_ddg = DuckDuckGoSearchRun(region="us-en")


@tool
def search_tool(query: str) -> str:
    """Search the web for current information, news, or recent updates."""
    try:
        result = _ddg.invoke(query)
        if not result or not result.strip():
            return "Web search returned no results for that query."
        # Cap length to avoid overwhelming Groq's 8,000 TPM limit
        return result[:2500]
    except Exception as e:
        return f"Web search temporarily timed out or failed: {e}"


wikipedia_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
)


def _extract_video_id(url: str) -> Optional[str]:
    """Extracts the 11-character YouTube video ID from common URL formats."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


@tool("youtube_transcript")
def youtube_transcript_tool(url: str) -> str:
    """Fetch the text transcript of a YouTube video URL so it can be summarized."""
    video_id = _extract_video_id(url)
    if not video_id:
        return "Could not find a valid YouTube video ID in that URL."

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(video_id)
            text = " ".join(item["text"] for item in entries)
        else:
            api = YouTubeTranscriptApi()
            transcript = api.fetch(video_id)
            text = " ".join(snippet.text for snippet in transcript)

        # Cap to 3,000 chars to stay safely under Groq's 8,000 TPM limit
        if len(text) > 3000:
            text = text[:3000] + "\n...[transcript truncated to fit token limit]"
        return text
    except Exception as e:
        return f"Could not fetch YouTube transcript: {e}"


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    r = requests.get(url)
    return r.json()


@tool
def generate_image(prompt: str) -> str:
    """
    Generate an image from a detailed text prompt.
    Tries Hugging Face InferenceClient (FLUX.1-schnell) first if HF_API_KEY is set,
    then falls back to Pollinations.ai with retry logic.
    Returns IMAGE_PATH:<local_file_path>.
    """
    file_path = f"generated_images/img_{int(time.time())}.png"
    hf_api_key = os.environ.get("HF_API_KEY")

    # 1. Primary: Hugging Face Inference API
    if hf_api_key:
        try:
            client = InferenceClient(token=hf_api_key)
            image = client.text_to_image(
                prompt,
                model="black-forest-labs/FLUX.1-schnell",
            )
            image.save(file_path)
            return f"IMAGE_PATH:{file_path}"
        except Exception as e:
            print(f"[HF IMAGE GEN ERROR]: {e}")

    # 2. Fallback: Pollinations.ai with User-Agent and retries
    encoded_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1024&height=1024&nologo=true"
    headers = {"User-Agent": "Mozilla/5.0"}

    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, headers=headers, timeout=60)
            if response.status_code == 503:
                last_error = "503 Service Unavailable"
                time.sleep(2 * (attempt + 1))
                continue
            response.raise_for_status()

            with open(file_path, "wb") as f:
                f.write(response.content)
            return f"IMAGE_PATH:{file_path}"
        except Exception as e:
            last_error = str(e)
            time.sleep(2)

    return f"Error generating image: {last_error}"


@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    # Cap each chunk at 1200 chars to stay safely under Groq's 8000 TPM limit
    context = [doc.page_content[:1200] for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


tools = [
    search_tool,
    wikipedia_tool,
    youtube_transcript_tool,
    get_stock_price,
    calculator,
    generate_image,
    rag_tool,
]

llm_with_tools = llm.bind_tools(tools)


# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_prompt = SystemMessage(
        content=(
            "You are a helpful AI assistant with access to tools: "
            "`wikipedia` (for encyclopedia facts), "
            "`youtube_transcript` (for summarizing or reading YouTube video URLs), "
            "`search_tool` (for live web search), "
            "`get_stock_price` (for stock quotes), "
            "`calculator` (for math), "
            "`generate_image` (for creating images), and "
            "`rag_tool` (ONLY when the user asks about an uploaded PDF). "
            f"If the user asks about their uploaded PDF, call `rag_tool` with thread_id `{thread_id}`. "
            "For YouTube video links, ALWAYS call `youtube_transcript`. "
            "For image requests, immediately call `generate_image`. "
            "After calling `generate_image`, do NOT output any markdown image links—just briefly tell the user the image is ready. "
            "Whenever a tool returns results, ALWAYS directly answer the user's question by summarizing those results. "
            "If a tool returns an error or empty result, clearly explain that to the user—never give a generic greeting."
        )
    )

    # Trim history to the last 6 messages to stay under Groq's 8,000 TPM limit
    recent_messages = state["messages"][-6:]
    messages = [system_prompt] + recent_messages
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools, handle_tool_errors=True)

# -------------------
# 6. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_thread_titles():
    """Returns a dict mapping each thread_id to a short title from its first human message."""
    titles = {}
    for thread_id in retrieve_all_threads():
        state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
        messages = state.values.get("messages", [])
        title = "New Chat"
        for msg in messages:
            if isinstance(msg, HumanMessage) and msg.content:
                text = msg.content.strip()
                title = text[:28] + ("..." if len(text) > 28 else "")
                break
        titles[thread_id] = title
    return titles


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})