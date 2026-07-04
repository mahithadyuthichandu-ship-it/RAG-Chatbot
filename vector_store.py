from langchain_chroma import Chroma
import os

DB_DIRECTORY = "chroma_db"


def create_vector_store(chunks, embedding_model):
    """
    Creates a new ChromaDB vector store from document chunks.
    """

    # Remove old database if it exists
    if os.path.exists(DB_DIRECTORY):
        import shutil
        shutil.rmtree(DB_DIRECTORY)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_DIRECTORY
    )

    return vector_store


def load_vector_store(embedding_model):
    """
    Loads an existing ChromaDB vector store.
    """

    vector_store = Chroma(
        persist_directory=DB_DIRECTORY,
        embedding_function=embedding_model
    )

    return vector_store


def similarity_search(vector_store, query, k=4):
    """
    Returns the top-k most relevant document chunks.
    """

    return vector_store.similarity_search(query, k=k)