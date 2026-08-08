from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import shutil
from pathlib import Path
from rag_chain import init_rag
import os

app = FastAPI(title="RAG Pipeline with OpenRouter")

# Create data directory if it doesn't exist
DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)

# Global RAG chain instance
rag_chain = None

class QuestionRequest(BaseModel):
    question: str

@app.on_event("startup")
async def startup_event():
    """Initialize RAG on startup if documents exist"""
    global rag_chain
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if pdf_files:
        print("📄 Found existing documents, initializing RAG...")
        rag_chain = init_rag()
        print("✅ RAG initialized!")

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document"""
    global rag_chain
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(400, "Only PDF files are allowed")
    
    # Save file
    file_path = DATA_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Reinitialize RAG with new document
    print(f"📄 New document uploaded: {file.filename}")
    rag_chain = init_rag()
    
    return {"message": f"Document {file.filename} uploaded and processed successfully"}

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """Ask a question about the document"""
    global rag_chain
    
    if rag_chain is None:
        raise HTTPException(400, "No document loaded. Please upload a PDF first.")
    
    try:
        answer = rag_chain.invoke(request.question)
        return {"question": request.question, "answer": answer}
    except Exception as e:
        raise HTTPException(500, f"Error generating answer: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def get_ui():
    """Simple web interface"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Chat - OpenRouter</title>
        <style>
            body { font-family: Arial; max-width: 800px; margin: 50px auto; padding: 20px; }
            #chat { border: 1px solid #ccc; padding: 20px; min-height: 300px; margin: 20px 0; }
            .question { color: blue; margin: 10px 0; }
            .answer { color: green; margin: 10px 0 20px 20px; border-left: 3px solid green; padding-left: 10px; }
            input[type="text"] { width: 70%; padding: 10px; }
            button { padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer; }
            #file-upload { margin: 20px 0; }
        </style>
    </head>
    <body>
        <h1>📄 Chat with Your Document</h1>
        <p>Upload a PDF and ask questions about it!</p>
        
        <div id="file-upload">
            <input type="file" id="fileInput" accept=".pdf">
            <button onclick="uploadFile()">Upload PDF</button>
        </div>
        
        <div id="chat">
            <p><em>Upload a document to start chatting...</em></p>
        </div>
        
        <div>
            <input type="text" id="questionInput" placeholder="Ask a question about the document...">
            <button onclick="askQuestion()">Ask</button>
        </div>
        
        <script>
            async function uploadFile() {
                const fileInput = document.getElementById('fileInput');
                const file = fileInput.files[0];
                if (!file) return alert('Please select a PDF file');
                
                const formData = new FormData();
                formData.append('file', file);
                
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const result = await response.json();
                alert(result.message);
                document.getElementById('chat').innerHTML = '<p><em>Document loaded! Ask questions below.</em></p>';
            }
            
            async function askQuestion() {
                const input = document.getElementById('questionInput');
                const question = input.value.trim();
                if (!question) return;
                
                const chat = document.getElementById('chat');
                chat.innerHTML += `<div class="question">❓ ${question}</div>`;
                chat.innerHTML += `<div class="answer">🤔 Thinking...</div>`;
                
                const response = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question })
                });
                
                const result = await response.json();
                
                // Replace the thinking message
                const answers = chat.getElementsByClassName('answer');
                const lastAnswer = answers[answers.length - 1];
                lastAnswer.textContent = `💡 ${result.answer}`;
                
                input.value = '';
                chat.scrollTop = chat.scrollHeight;
            }
        </script>
    </body>
    </html>
    """