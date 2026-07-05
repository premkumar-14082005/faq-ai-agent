import json
import io
from typing import List
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extracts raw text from a PDF file byte stream."""
    pdf_file = io.BytesIO(file_bytes)
    reader = PdfReader(pdf_file)
    text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n--- Page {page_num + 1} ---\n" + page_text
    return text

def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decodes raw text bytes to a string, handling encoding issues."""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")

def parse_json_faq(file_bytes: bytes) -> List[Document]:
    """
    Intelligently parses JSON bytes representing FAQs.
    Supports formats:
    1. List of QA objects: [{"question": "...", "answer": "..."}, ...]
    2. Dict mapping: {"question": "answer", ...}
    
    Returns a list of LangChain Document objects.
    """
    try:
        data = json.loads(file_bytes.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Invalid JSON format: {str(e)}")
        
    documents = []
    
    # Case 1: Array of objects
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                # Try common key naming conventions
                q_keys = ["question", "q", "query", "title"]
                a_keys = ["answer", "a", "response", "content"]
                
                q_val = None
                a_val = None
                
                for k in q_keys:
                    if k in item:
                        q_val = item[k]
                        break
                for k in a_keys:
                    if k in item:
                        a_val = item[k]
                        break
                
                if q_val and a_val:
                    text_content = f"Question: {q_val}\nAnswer: {a_val}"
                    documents.append(Document(
                        page_content=text_content,
                        metadata={"source": "json_upload", "index": idx, "type": "faq_pair", "category": item.get("category", "General")}
                    ))
                else:
                    # Fallback to stringifying the dict
                    text_content = json.dumps(item, indent=2)
                    documents.append(Document(
                        page_content=text_content,
                        metadata={"source": "json_upload", "index": idx, "type": "raw_object"}
                    ))
            else:
                # Array of strings or other scalar values
                text_content = str(item)
                documents.append(Document(
                    page_content=text_content,
                    metadata={"source": "json_upload", "index": idx, "type": "scalar"}
                ))
                
    # Case 2: Dictionary of question-answer pairs
    elif isinstance(data, dict):
        for idx, (question, answer) in enumerate(data.items()):
            if isinstance(answer, (dict, list)):
                # If values are complex, dump them as string
                text_content = f"Topic/Question: {question}\nDetails: {json.dumps(answer, indent=2)}"
            else:
                text_content = f"Question: {question}\nAnswer: {str(answer)}"
            
            documents.append(Document(
                page_content=text_content,
                metadata={"source": "json_upload", "key": question, "index": idx, "type": "faq_pair", "category": "General"}
            ))
    else:
        # Scalar JSON
        documents.append(Document(
            page_content=str(data),
            metadata={"source": "json_upload", "type": "scalar_json"}
        ))
        
    return documents

def process_uploaded_file(file_name: str, file_bytes: bytes) -> List[Document]:
    """
    Main entry point for processing uploaded files.
    Parses content according to file extensions and splits text files into logical chunks.
    """
    ext = file_name.split(".")[-1].lower()
    
    if ext == "pdf":
        raw_text = extract_text_from_pdf(file_bytes)
        # Use LangChain Text Splitter for unstructured files
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=80,
            separators=["\n\n", "\n", " ", ""]
        )
        docs = splitter.create_documents(
            texts=[raw_text],
            metadatas=[{"source": file_name, "type": "pdf_document"}]
        )
        return docs
        
    elif ext == "txt":
        raw_text = extract_text_from_txt(file_bytes)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        docs = splitter.create_documents(
            texts=[raw_text],
            metadatas=[{"source": file_name, "type": "text_document"}]
        )
        return docs
        
    elif ext == "json":
        # JSON files are structured, so parse_json_faq returns complete pre-chunked Document objects
        return parse_json_faq(file_bytes)
        
    else:
        raise ValueError(f"Unsupported file format: {ext}")
