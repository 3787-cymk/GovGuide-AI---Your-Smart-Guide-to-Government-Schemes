from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

def store_embeddings_faiss(documents: list[Document], embeddings) -> FAISS:
    """
    Store embeddings for the documents using FAISS vectorstore.
    """
    try:
        vectorstore = FAISS.from_documents(documents, embeddings)
        return vectorstore
    except Exception as e:
        raise Exception(f"Error creating FAISS vectorstore: {e}")

def get_faiss_retriever(vectorstore: FAISS):
    """
    Creates a retriever from FAISS vectorstore.
    """
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
