from pdf_processor import load_pdfs
from embedding_engine import split_documents, get_embedding_model
from vector_store import (
    create_vector_store,
    load_vector_store,
    similarity_search,
)
from ollama_engine import generate_answer


def process_pdfs(uploaded_files):
    """
    Process uploaded PDFs:
    1. Load PDFs
    2. Split into chunks
    3. Create embeddings
    4. Store in ChromaDB
    """

    documents = load_pdfs(uploaded_files)

    chunks = split_documents(documents)

    embedding_model = get_embedding_model()

    create_vector_store(chunks, embedding_model)


def answer_question(question):
    """
    Answer a question using Retrieval-Augmented Generation (RAG).
    """

    embedding_model = get_embedding_model()

    vector_store = load_vector_store(embedding_model)

    docs = similarity_search(
        vector_store,
        question,
        k=4
    )

    if len(docs) == 0:
        return "I couldn't find any relevant information in the uploaded PDFs."

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    answer = generate_answer(
        context=context,
        question=question
    )

    # Collect source PDFs
    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "Unknown")

        text = f"📄 {source} (Page {page + 1 if isinstance(page, int) else page})"

        if text not in sources:
            sources.append(text)

    answer += "\n\n---\n### Sources\n"

    for src in sources:
        answer += f"- {src}\n"

    return answer