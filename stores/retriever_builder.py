import logging
# from langchain.retrievers.multi_query import MultiQueryRetriever
# from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
# from langchain.chains import LLMChain
from langchain_core.prompts import PromptTemplate
# from langchain.retrievers import ParentDocumentRetriever
# from langchain.storage import InMemoryStore
from processing.documents import get_parent_child_splitters

import configs.config as config
from llm_setup.builder import get_llm
from stores.chroma import get_retriever as get_chroma_retriever
from stores.faiss_store import get_faiss_retriever
# Assumes FAISS getter is implemented similarly if config.VECTOR_STORE_TYPE == "faiss"

logger = logging.getLogger(__name__)

def build_advanced_retriever(base_vectorstore, raw_documents, chunks, embeddings):
    """
    Builds an advanced retriever based on config toggles.
    Includes: MultiQuery, HyDE, BM25 Ensemble, Parent-Child.
    """
    llm = get_llm()
    
    # 1. Base Vector Retriever or Parent-Child Retriever
    if config.USE_PARENT_CHILD:
        logger.warning("ParentDocumentRetriever is disabled due to missing langchain dependencies.")
        # store = InMemoryStore()
        # parent_splitter, child_splitter = get_parent_child_splitters()
        
        # retriever = ParentDocumentRetriever(
        #     vectorstore=base_vectorstore,
        #     docstore=store,
        #     child_splitter=child_splitter,
        #     parent_splitter=parent_splitter,
        # )
        # # Add documents to the retriever (this handles splitting and adding to both stores)
        # retriever.add_documents(raw_documents, ids=None)
        
        # Fallback to standard
        retriever = base_vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )
        
    else:
        # Standard Retriever
        # Make sure base_vectorstore already has chunks added (done in app.py)
        retriever = base_vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )
    
    # 2. Add MultiQuery
    if config.USE_MULTI_QUERY:
        logger.warning("MultiQueryRetriever is disabled due to missing langchain dependencies on this environment.")
        # retriever = MultiQueryRetriever.from_llm(
        #     retriever=retriever,
        #     llm=llm
        # )
    
    # 3. Add HyDE (Hypothetical Document Embeddings)
    # HyDE typically intercepts the embedding of the query, but we can implement it as a chain
    # before retrieval or use LangChain's existing HyDE wrapper if available.
    if config.USE_HYDE:
        logger.info("Enabling HyDE (Hypothetical Document Embedder)")
        # Note: True HyDE replaces the query string with a generated hypothetical answer
        # before retrieving. For simplicity, we can do this dynamically before calling retriever.invoke()
        # in the main logic, or use Langchain's HypotheticalDocumentEmbedder (which wraps embeddings).
        # We will handle HyDE at the query level in app.py for simplicity and transparency.
        pass

    # 4. Ensemble with BM25 (TF-IDF equivalent representation)
    if config.USE_ENSEMBLE_BM25 and raw_documents:
        logger.warning("EnsembleRetriever is disabled due to missing langchain dependencies on this environment.")
        # docs_for_bm25 = chunks if chunks else raw_documents
        # bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
        # bm25_retriever.k = 5
        
        # Combine vector and BM25
        # retriever = EnsembleRetriever(
        #     retrievers=[bm25_retriever, retriever],
        #     weights=[0.4, 0.6]
        # )
        
    return retriever

def generate_hyde_query(query: str) -> str:
    """
    Generate a hypothetical document for the user query for HyDE.
    """
    llm = get_llm()
    prompt = PromptTemplate(
        input_variables=["question"],
        template="""Please write a brief informative paragraph discussing an Indian Government Scheme that answers the following question. 
        Focus on facts, eligibility, and benefits.

        Question: {question}
        
        Hypothetical Answer:"""
    )
    # Depending on LCEL, we can just use `prompt | llm`
    chain = prompt | llm
    response = chain.invoke({"question": query})
    if hasattr(response, "content"):
        return response.content
    return response
