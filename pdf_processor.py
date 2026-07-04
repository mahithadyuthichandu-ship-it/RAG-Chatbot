from langchain_community.document_loaders import PyPDFLoader
import os
import tempfile


def load_pdfs(uploaded_files):
    """
    Loads multiple PDFs and returns LangChain documents.
    Each document contains page content and metadata.
    """

    documents = []

    for uploaded_file in uploaded_files:

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        # Load PDF
        loader = PyPDFLoader(temp_path)
        pages = loader.load()

        # Add original filename to metadata
        for page in pages:
            page.metadata["source"] = uploaded_file.name

        documents.extend(pages)

        # Delete temporary file
        os.remove(temp_path)

    return documents