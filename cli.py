"""
cli.py
-------
Quick terminal-based tester for the RAG pipeline — useful for debugging
before/without the Streamlit UI.

Usage:
    python cli.py path/to/document.pdf --provider groq
"""

import argparse
from dotenv import load_dotenv

from rag_pipeline import load_document, split_into_chunks, build_vectorstore, build_qa_chain, ask_question

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="RAG Document Q&A — terminal tester")
    parser.add_argument("file_path", help="Path to a PDF/DOCX/TXT file")
    parser.add_argument("--provider", default="groq", choices=["groq", "gemini", "openai"])
    args = parser.parse_args()

    print(f"Loading and chunking '{args.file_path}'...")
    docs = load_document(args.file_path)
    chunks = split_into_chunks(docs)
    print(f"Created {len(chunks)} chunks. Embedding and storing in ChromaDB...")

    vectordb = build_vectorstore(chunks)
    qa_chain = build_qa_chain(vectordb, provider=args.provider)

    print("\nReady! Ask questions about the document (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        answer, sources = ask_question(qa_chain, question)
        print(f"\nBot: {answer}\n")
        print(f"(based on {len(sources)} retrieved chunks)\n")


if __name__ == "__main__":
    main()
