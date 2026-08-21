"""
app.py
-------
Streamlit chat UI for the Document Q&A RAG chatbot.

Run with:
    streamlit run app.py

Flow:
    1. User picks an LLM provider (Groq/Gemini/OpenAI) and enters API key in sidebar
       (or it's picked up automatically from a .env file)
    2. User uploads a PDF/DOCX/TXT
    3. Document gets chunked, embedded, and stored in ChromaDB (shown with a progress spinner)
    4. User chats with the document — each answer shows which chunks it was based on
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import process_document, build_qa_chain, ask_question

load_dotenv()  # picks up keys from a local .env file if present

st.set_page_config(page_title="Document Q&A Chatbot (RAG)", layout="wide")
st.title("📄 Resume / Document Q&A Chatbot")
st.caption("Upload a PDF/DOCX/TXT and ask questions about it — powered by RAG (LangChain + ChromaDB)")

# ---------------- Sidebar: provider + API key ----------------
st.sidebar.header("⚙️ Settings")

provider = st.sidebar.selectbox(
    "LLM Provider",
    options=["groq", "gemini", "openai"],
    format_func=lambda x: {"groq": "Groq (free, fast)", "gemini": "Google Gemini (free tier)",
                            "openai": "OpenAI (paid)"}[x],
)

key_env_map = {"groq": "GROQ_API_KEY", "gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}
env_var = key_env_map[provider]

api_key_input = st.sidebar.text_input(
    f"{env_var}",
    value=os.environ.get(env_var, ""),
    type="password",
    help="Leave blank if you've already set this in a .env file.",
)
if api_key_input:
    os.environ[env_var] = api_key_input

top_k = st.sidebar.slider("Chunks to retrieve per question (k)", 2, 8, 4)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Get a free API key:**\n"
    "- Groq: https://console.groq.com/keys\n"
    "- Gemini: https://aistudio.google.com/apikey"
)

# ---------------- Session state ----------------
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text, sources)
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

# ---------------- Document upload ----------------
uploaded_file = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"])

if uploaded_file is not None and uploaded_file.name != st.session_state.doc_name:
    with st.spinner(f"Reading, chunking, and embedding '{uploaded_file.name}'..."):
        vectordb, num_chunks = process_document(
            uploaded_file.getvalue(), uploaded_file.name
        )
        st.session_state.vectordb = vectordb
        st.session_state.doc_name = uploaded_file.name
        st.session_state.chat_history = []  # reset chat for new document
    st.success(f"'{uploaded_file.name}' processed into {num_chunks} chunks and indexed in ChromaDB ✅")

if st.session_state.vectordb is not None:
    if not os.environ.get(env_var):
        st.warning(f"Enter your {env_var} in the sidebar to start chatting.")
    else:
        # (Re)build the QA chain if provider/key/k changed
        st.session_state.qa_chain = build_qa_chain(
            st.session_state.vectordb, provider=provider, k=top_k
        )

        st.subheader(f"💬 Chat about: {st.session_state.doc_name}")

        # Render chat history
        for role, text, sources in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(text)
                if role == "assistant" and sources:
                    with st.expander("View source chunks used"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(src[:500] + ("..." if len(src) > 500 else ""))

        # Chat input
        question = st.chat_input("Ask something about the document...")
        if question:
            st.session_state.chat_history.append(("user", question, None))
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer, sources = ask_question(st.session_state.qa_chain, question)
                    except Exception as e:
                        answer, sources = f"⚠️ Error: {e}", []
                st.markdown(answer)
                if sources:
                    with st.expander("View source chunks used"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(src[:500] + ("..." if len(src) > 500 else ""))

            st.session_state.chat_history.append(("assistant", answer, sources))
else:
    st.info("👆 Upload a PDF, DOCX, or TXT file to get started.")
