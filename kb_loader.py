from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document  # ✅ Fixed import
from langchain_text_splitters import RecursiveCharacterTextSplitter  # ✅ Fixed import

def load_pdf_files(data_dir="./data"):
    """Load all PDFs from directory with metadata"""
    docs = []
    pdf_files = list(Path(data_dir).glob('**/*.pdf'))
    
    if not pdf_files:
        print(f"⚠️ No PDF files found in {data_dir}")
        return docs
    
    for pdf_path in pdf_files:
        print(f"📖 Loading {pdf_path}")
        try:
            pdf_reader = PdfReader(pdf_path)
            for page_num, page in enumerate(pdf_reader.pages, 1):
                text = page.extract_text()
                if text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            'title': pdf_path.name,
                            'page': page_num,
                            'source': str(pdf_path)
                        }
                    )
                    docs.append(doc)
            print(f"✅ Loaded {len(pdf_reader.pages)} pages")
        except Exception as e:
            print(f"❌ Error loading {pdf_path}: {e}")
    
    return docs

def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    """Split into chunks for better retrieval"""
    if not docs:
        return []
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return text_splitter.split_documents(docs)