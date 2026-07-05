import os
import shutil
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

DB_DIR = "faiss_db"

def get_embeddings(api_key: Optional[str] = None) -> GoogleGenerativeAIEmbeddings:
    """
    Initializes and returns the Google Generative AI embeddings model.
    Passes or configures the api_key if provided, else reads from environment.
    """
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        os.environ["GEMINI_API_KEY"] = api_key
    
    # Using the standard Google Generative AI embedding model
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def build_vector_store(documents: List[Document], api_key: str) -> FAISS:
    """
    Creates a new FAISS vector store from a list of documents
    and saves it to the local directory.
    """
    embeddings = get_embeddings(api_key)
    
    # Build vector store from document text chunks
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # Save the index locally for faster loading
    save_vector_store(vector_store)
    return vector_store

def save_vector_store(vector_store: FAISS, folder_path: str = DB_DIR) -> None:
    """Saves the FAISS index to a local directory."""
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    vector_store.save_local(folder_path)

def load_local_vector_store(api_key: str, folder_path: str = DB_DIR) -> Optional[FAISS]:
    """
    Loads a saved FAISS index from the local directory if it exists.
    Requires allow_dangerous_deserialization=True since it loads pickle data.
    """
    if not os.path.exists(folder_path) or not os.listdir(folder_path):
        return None
        
    try:
        embeddings = get_embeddings(api_key)
        vector_store = FAISS.load_local(
            folder_path, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        return vector_store
    except Exception as e:
        print(f"Error loading local FAISS store: {e}")
        return None

def get_relevant_context(vector_store: FAISS, query: str, k: int = 4, score_threshold: float = 0.8) -> List[Document]:
    """
    Retrieves the most semantically relevant documents matching the query.
    Filter results by custom similarity score threshold if possible.
    Note: FAISS similarity_search_with_score returns (document, L2_distance).
    Lower distance means higher similarity.
    """
    # We perform similarity search with score to evaluate relevance
    results_with_scores = vector_store.similarity_search_with_score(query, k=k)
    
    relevant_docs = []
    for doc, score in results_with_scores:
        # For FAISS, L2 distance is typically used.
        # A distance < 1.0 or 1.2 is generally quite relevant.
        # We can pass through results and attach score in metadata for reference.
        doc.metadata["similarity_score"] = float(score)
        relevant_docs.append(doc)
        
    return relevant_docs

def clear_local_vector_store(folder_path: str = DB_DIR) -> None:
    """Removes the local vector store folder."""
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
