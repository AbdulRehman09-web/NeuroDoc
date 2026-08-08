import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

from vector_store import create_vector_db
from kb_loader import load_pdf_files, split_documents
from openrouter_llm import OpenRouterLLM

load_dotenv()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def init_rag():
    """Initialize the complete RAG pipeline with OpenRouter"""
    
    print("📄 Loading documents...")
    docs = load_pdf_files()
    if not docs:
        print("❌ No documents found! Please add PDF files to the ./data directory")
        return None
    
    chunks = split_documents(docs)
    print(f"✅ Loaded {len(chunks)} chunks")
    
    print("🔢 Creating vector embeddings...")
    db = create_vector_db(chunks)
    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    print("✅ Vector store ready")
    
    llm = OpenRouterLLM(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
        model="openrouter/free",
        temperature=0.0,
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based ONLY on the provided context.
        If the answer cannot be found in the context, say "I cannot find this information in the document."
        Do not use any outside knowledge.
        
        Context:
        {context}
        """),
        ("human", "{question}")
    ])
    
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain