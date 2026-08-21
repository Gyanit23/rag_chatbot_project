"""
rag_pipeline.py
-----------------
Core Retrieval-Augmented Generation (RAG) logic, used by app.py (Streamlit UI).

Pipeline:
    1. Load document (PDF / DOCX / TXT)
    2. Split into overlapping chunks
    3. Embed chunks (free local HuggingFace embeddings by default)
    4. Store embeddings in ChromaDB (local, on-disk vector store)
    5. On a question: embed the question, retrieve top-k similar chunks
    6. Stuff retrieved chunks + question into a prompt, send to an LLM
    7. Return the answer + the source chunks used (for transparency / anti-hallucination)
"""

import os
import shutil
import tempfile

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# ---------------------------------------------------------------------------
# 1. Prompt template — this is the "prompt engineering" part.
#    It explicitly tells the LLM to only use the provided context, and to
#    admit when it doesn't know — this is what reduces hallucinations.
# ---------------------------------------------------------------------------
QA_PROMPT = PromptTemplate(
    template="""You are a helpful assistant answering questions about a document.
Use ONLY the following context to answer the question. If the answer is not
contained in the context, say "I couldn't find that in the document" — do NOT
make up an answer.

Context:
{context}

Question: {question}

Answer (be concise and cite specific details from the context where relevant):""",
    input_variables=["context", "question"],
)


def load_document(file_path: str):
    """Pick the right LangChain loader based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")
    return loader.load()


def split_into_chunks(documents, chunk_size: int = 1000, chunk_overlap: int = 150):
    """
    Split long documents into smaller overlapping chunks.
    Overlap helps preserve context that would otherwise be cut across chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings():
    """
    Free, local, no-API-key-needed embedding model.
    Runs on CPU, downloads once (~80MB) and is cached by HuggingFace afterwards.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vectorstore(chunks, persist_directory: str = "chroma_db"):
    """
    Embed all chunks and store them in a local ChromaDB instance on disk.
    Wiping any previous DB at the same path keeps things simple for a fresh upload.
    """
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)

    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectordb


def get_llm(provider: str = "groq", model_name: str = None):
    """
    Returns a LangChain chat model for the chosen provider.
    Requires the relevant API key to be set as an environment variable
    (see .env.example). Groq is free and fast — good default for a demo.
    """
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model_name or "llama-3.1-8b-instant",
            temperature=0.1,
            api_key=os.environ.get("GROQ_API_KEY"),
        )
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name or "gemini-1.5-flash",
            temperature=0.1,
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model_name or "gpt-4o-mini",
            temperature=0.1,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'groq', 'gemini', or 'openai'.")


def build_qa_chain(vectordb, provider: str = "groq", k: int = 4):
    """
    Wraps the vector store + LLM into a single RetrievalQA chain:
    question -> retrieve top-k chunks -> stuff into prompt -> LLM -> answer.
    """
    llm = get_llm(provider=provider)
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT},
    )
    return qa_chain


def process_document(uploaded_file_bytes: bytes, filename: str, persist_directory: str = "chroma_db"):
    """
    End-to-end helper: takes raw uploaded file bytes, saves temporarily,
    loads + chunks + embeds + stores. Returns the built vector store.
    """
    suffix = os.path.splitext(filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file_bytes)
        tmp_path = tmp.name

    try:
        docs = load_document(tmp_path)
        chunks = split_into_chunks(docs)
        vectordb = build_vectorstore(chunks, persist_directory=persist_directory)
    finally:
        os.remove(tmp_path)

    return vectordb, len(chunks)


def ask_question(qa_chain, question: str):
    """
    Run a question through the QA chain.
    Returns (answer_text, list_of_source_chunk_texts).
    """
    result = qa_chain.invoke({"query": question})
    answer = result["result"]
    sources = [doc.page_content for doc in result.get("source_documents", [])]
    return answer, sources
