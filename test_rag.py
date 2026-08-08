from rag_chain import init_rag
import time
import os

def main():
    print("🚀 Initializing RAG pipeline...")
    chain = init_rag()
    
    if chain is None:
        print("❌ Failed to initialize RAG. Please check:")
        print("  1. Do you have PDF files in ./data directory?")
        print("  2. Is your OPENROUTER_API_KEY set in .env file?")
        return
    
    print("✅ RAG pipeline ready!\n")
    
    questions = [
    "What is the purpose of the print() function in Python?",
    "What are Boolean values?",
    "What is a traceback?",
    "What happens when n = n + 1 is used inside a while loop that was supposed to decrease n?",
    "How can you iterate over every character in a string?",
    "What are list comprehensions?",
    "What is the difference between keys(), values(), and items()?",
    "What is a nested dictionary?",
    "Why are functions useful in Python programming?",
    "What are three pieces of information provided by a Python error message?",
    "How can you use a loop and a dictionary to count how many times each character appears in a string?",
    "Which chapter introduces dictionaries?",
    "Which chapters cover loops, functions, dictionaries, recursion, files, and data science?",
    "What exercise does the book give for repeatedly accepting input until the user enters 'begin'?",
    "According to the Introduction to Python Programming book, what is the latest Python version in 2026?",
]
    
    print("=" * 60)
    for i, q in enumerate(questions, 1):
        print(f"\n❓ Question {i}: {q}")
        print("🤔 Thinking...")
        
        start_time = time.time()
        try:
            answer = chain.invoke(q)
            elapsed = time.time() - start_time
            print(f"💡 Answer ({elapsed:.2f}s):\n{answer}\n")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 40)

if __name__ == "__main__":
    main()