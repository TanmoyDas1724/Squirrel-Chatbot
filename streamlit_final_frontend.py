import os
import re
import time
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_final_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_thread_titles,
    retrieve_all_threads,
    thread_document_metadata,
)

# ************************ Page Config ****************************
st.set_page_config(
    page_title="Squirrel AI Studio",
    page_icon="🐿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ************************ Utility Functions **********************


def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["pending_prompt"] = None
    st.session_state["uploader_key"] += 1


def add_thread(thread_id, title="New Chat"):
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)
    if tid not in st.session_state["thread_titles"]:
        st.session_state["thread_titles"][tid] = title


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    return state.values.get("messages", [])


def get_thread_title(thread_id):
    tid = str(thread_id)
    return st.session_state["thread_titles"].get(tid, "New Chat")


def extract_image_path(text: str):
    match = re.search(r"IMAGE_PATH:([^\s\n]+)", str(text))
    if match:
        path = match.group(1).strip()
        if os.path.exists(path):
            return path
    return None


def render_image(img_path: str):
    st.image(img_path, caption="Generated Image", use_container_width=True)
    with open(img_path, "rb") as file:
        st.download_button(
            label="Download Image",
            data=file,
            file_name=os.path.basename(img_path),
            mime="image/png",
            icon=":material/download:",
            key=f"dl_{img_path}_{uuid.uuid4().hex[:6]}",
        )


def submit_prompt(prompt: str, thread_key: str):
    """Stores the user's prompt and immediately reruns so the welcome cards disappear."""
    if len(st.session_state["message_history"]) == 0:
        short_title = prompt[:28] + ("..." if len(prompt) > 28 else "")
        st.session_state["thread_titles"][thread_key] = short_title

    st.session_state["message_history"].append(
        {"role": "user", "content": prompt, "image_path": None}
    )
    st.session_state["pending_prompt"] = prompt
    st.rerun()


# ************************** Session Setup ************************

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = [str(t) for t in retrieve_all_threads()]

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {
        str(k): v for k, v in retrieve_all_thread_titles().items()
    }

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})

# *********************** Sidebar UI ******************************

with st.sidebar:
    st.title("🐿️ Squirrel AI")
    st.caption("RAG • YouTube • Wikipedia • Web • Images")

    if st.button(
        "New Chat",
        type="primary",
        icon=":material/add:",
        use_container_width=True,
    ):
        reset_chat()
        st.rerun()

    st.divider()
    with st.expander("💬 My Conversations", expanded=True):
        for tid in st.session_state["chat_threads"][::-1]:
            title = get_thread_title(tid)
            is_active = tid == thread_key
            if st.button(
                title,
                key=f"thread_{tid}",
                type="secondary" if not is_active else "primary",
                icon=":material/chat_bubble_outline:",
                use_container_width=True,
            ):
                st.session_state["thread_id"] = tid
                st.session_state["pending_prompt"] = None
                st.session_state["uploader_key"] += 1
                messages = load_conversation(tid)

                temp_messages = []
                for msg in messages:
                    if isinstance(msg, HumanMessage):
                        temp_messages.append(
                            {"role": "user", "content": msg.content, "image_path": None}
                        )
                    elif isinstance(msg, ToolMessage):
                        img_path = extract_image_path(msg.content)
                        if img_path:
                            temp_messages.append(
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "image_path": img_path,
                                }
                            )
                    elif isinstance(msg, AIMessage) and msg.content:
                        temp_messages.append(
                            {
                                "role": "assistant",
                                "content": msg.content,
                                "image_path": None,
                            }
                        )

                st.session_state["message_history"] = temp_messages
                st.session_state["ingested_docs"].setdefault(tid, {})
                st.rerun()

    st.divider()
    with st.popover("🛠️ Available Tools", use_container_width=True):
        st.markdown(
            "- **PDF RAG:** Ask questions about any uploaded PDF\n"
            "- **YouTube:** Paste a link to summarize the video\n"
            "- **Wikipedia:** Quick encyclopedia lookups\n"
            "- **Web Search:** Live DuckDuckGo updates\n"
            "- **Stock Price:** Real-time Alpha Vantage quotes\n"
            "- **Calculator:** Accurate arithmetic\n"
            "- **Image Gen:** Free AI image creation"
        )

# ************************* Main UI *******************************

welcome_placeholder = st.empty()

# Welcome screen only renders when there are NO messages yet
if not st.session_state["message_history"]:
    with welcome_placeholder.container():
        st.title("🐿️ Squirrel AI Studio")
        st.caption(
            "Your all-in-one assistant for PDF RAG, YouTube summaries, Wikipedia lookups, live search, and image generation."
        )
        st.divider()

        st.markdown("##### Choose a tool and enter your own prompt")

        # Row 1: PDF RAG & YouTube Summarizer
        top_left, top_right = st.columns(2)
        with top_left:
            with st.container(border=True):
                st.markdown("📄 **Summarize PDF**")
                st.caption("Upload a PDF and ask your own question.")

                uploaded_pdf = st.file_uploader(
                    "Upload a PDF",
                    type=["pdf"],
                    key=f"pdf_uploader_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                if uploaded_pdf:
                    if uploaded_pdf.name not in thread_docs:
                        with st.status("Indexing PDF…", expanded=True) as status_box:
                            summary = ingest_pdf(
                                uploaded_pdf.getvalue(),
                                thread_id=thread_key,
                                filename=uploaded_pdf.name,
                            )
                            thread_docs[uploaded_pdf.name] = summary
                            status_box.update(
                                label="✅ PDF indexed", state="complete", expanded=False
                            )

                if thread_docs:
                    latest_doc = list(thread_docs.values())[-1]
                    st.success(
                        f"Ready: **{latest_doc.get('filename')}** "
                        f"({latest_doc.get('chunks')} chunks • {latest_doc.get('documents')} pages)"
                    )
                else:
                    st.caption("No PDF indexed for this chat yet.")

                pdf_prompt = st.text_input(
                    "PDF Prompt",
                    placeholder="Type your question about the PDF...",
                    key=f"starter_pdf_prompt_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                if st.button("Send PDF Prompt", key="starter_pdf", use_container_width=True):
                    if not thread_docs:
                        st.warning("Please upload a PDF first.")
                    elif pdf_prompt.strip():
                        welcome_placeholder.empty()
                        submit_prompt(pdf_prompt.strip(), thread_key)
                    else:
                        st.warning("Please enter your prompt first.")

        with top_right:
            with st.container(border=True):
                st.markdown("📺 **YouTube Summarizer**")
                st.caption("Paste a YouTube link and write what you want to know.")
                yt_url = st.text_input(
                    "YouTube URL",
                    placeholder="https://www.youtube.com/watch?v=...",
                    key=f"starter_yt_url_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                yt_prompt = st.text_input(
                    "YouTube Prompt",
                    placeholder="What should I do with this video? (e.g. summarize key points)",
                    key=f"starter_yt_prompt_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                if st.button("Send YouTube Prompt", key="starter_yt", use_container_width=True):
                    if yt_url.strip() and yt_prompt.strip():
                        welcome_placeholder.empty()
                        submit_prompt(f"{yt_prompt.strip()} {yt_url.strip()}", thread_key)
                    elif not yt_url.strip():
                        st.warning("Please paste a YouTube link first.")
                    else:
                        st.warning("Please enter your prompt first.")

        # Row 2: Wikipedia & Image Generation
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("🌐 **Wikipedia Lookup**")
                st.caption("Enter any topic or question to look up on Wikipedia.")
                wiki_prompt = st.text_input(
                    "Wikipedia Prompt",
                    placeholder="Enter your Wikipedia topic or question...",
                    key=f"starter_wiki_prompt_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                if st.button("Search Wikipedia", key="starter_wiki", use_container_width=True):
                    if wiki_prompt.strip():
                        welcome_placeholder.empty()
                        submit_prompt(f"Search Wikipedia for: {wiki_prompt.strip()}", thread_key)
                    else:
                        st.warning("Please enter your prompt first.")

        with c2:
            with st.container(border=True):
                st.markdown("🎨 **Generate Image**")
                st.caption("Describe the image you want to create.")
                img_prompt = st.text_input(
                    "Image Prompt",
                    placeholder="Describe the image you want to generate...",
                    key=f"starter_img_prompt_{st.session_state['uploader_key']}",
                    label_visibility="collapsed",
                )
                if st.button("Generate Image", key="starter_img", use_container_width=True):
                    if img_prompt.strip():
                        welcome_placeholder.empty()
                        submit_prompt(f"Generate an image: {img_prompt.strip()}", thread_key)
                    else:
                        st.warning("Please enter your image prompt first.")
else:
    welcome_placeholder.empty()

# Render Chat History
chat_area = st.container()
with chat_area:
    for message in st.session_state["message_history"]:
        with st.chat_message(message["role"]):
            if message.get("image_path") and os.path.exists(message["image_path"]):
                render_image(message["image_path"])
            if message.get("content"):
                st.markdown(message["content"])

# Chat bar input (works on both the welcome screen and active conversations)
chat_input = st.chat_input(
    "Ask about your PDF, paste a YouTube link, search Wikipedia, or generate an image..."
)
if chat_input:
    welcome_placeholder.empty()
    submit_prompt(chat_input, thread_key)

# If there is a pending prompt to answer, stream the assistant's reply now
if st.session_state["pending_prompt"]:
    prompt_to_run = st.session_state["pending_prompt"]
    st.session_state["pending_prompt"] = None

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    generated_images = []
    status_holder = {"box": None}

    def stream_with_delay(prompt, config, delay=0.015):
        for message_chunk, _ in chatbot.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config=config,
            stream_mode="messages",
        ):
            if isinstance(message_chunk, ToolMessage):
                tool_name = getattr(message_chunk, "name", "tool")
                if status_holder["box"] is None:
                    status_holder["box"] = st.status(
                        f"🔧 Using `{tool_name}` …", expanded=True
                    )
                else:
                    status_holder["box"].update(
                        label=f"🔧 Using `{tool_name}` …",
                        state="running",
                        expanded=True,
                    )

                img_path = extract_image_path(message_chunk.content)
                if img_path and img_path not in generated_images:
                    generated_images.append(img_path)
                continue

            if isinstance(message_chunk, AIMessage) and message_chunk.content:
                yield message_chunk.content
                time.sleep(delay)

    with st.chat_message("assistant"):
        ai_message = st.write_stream(
            stream_with_delay(prompt_to_run, CONFIG, delay=0.015)
        )

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

        for img_path in generated_images:
            render_image(img_path)
            st.session_state["message_history"].append(
                {"role": "assistant", "content": "", "image_path": img_path}
            )

    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message, "image_path": None}
        )

    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"📄 Active Document: `{doc_meta.get('filename')}` "
            f"({doc_meta.get('chunks')} chunks • {doc_meta.get('documents')} pages)"
        )