import os
import shutil
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document  # ✅ Fixed import

def create_vector_db(texts: List[Document]):
    """Create vector database using free embedding model"""
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    store_dir = "store"
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)
    
    db = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=store_dir
    )
    db.persist()
    return db

def load_vector_db():
    """Load existing vector database"""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    return Chroma(
        persist_directory="store",
        embedding_function=embeddings
    )