import os
from typing import List, Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document

def get_chat_model(api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash") -> ChatGoogleGenerativeAI:
    """Initializes and returns the ChatGoogleGenerativeAI model."""
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        os.environ["GEMINI_API_KEY"] = api_key
    
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.2, # Low temperature for more factual FAQ answers
        max_tokens=500
    )

def generate_faq_response(
    query: str,
    retrieved_docs: List[Document],
    chat_history: List[Dict[str, str]],
    api_key: str
) -> str:
    """
    Generates an intelligent response using Gemini based on retrieved contexts,
    conversation history, and strict out-of-domain checks.
    """
    llm = get_chat_model(api_key)
    
    # Format retrieved documents as context string
    context_str = ""
    if retrieved_docs:
        context_str = "\n\n".join([
            f"[Document Segment {i+1} (Source: {doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}]"
            for i, doc in enumerate(retrieved_docs)
        ])
    else:
        context_str = "No uploaded FAQ documents or relevant context segments were found."

    # Define system prompt guiding behavior
    system_prompt = (
        "You are a futuristic, premium AI-Powered Intelligent FAQ Assistant.\n"
        "Your task is to answer user queries using the provided document context and chat history.\n\n"
        
        "CRITICAL RULES:\n"
        "1. SMALL TALK & GREETINGS: If the user query is a simple greeting (e.g. 'hi', 'hello', 'hey', 'good morning') "
        "or small talk, respond warmly and professionally as the Intelligent FAQ Assistant. Introduce your capabilities.\n"
        
        "2. DOCUMENT UPLOADS: If the user asks about how to upload documents, how to feed your database, "
        "or what file formats are supported, explain clearly and politely: 'You can upload documents in the left sidebar control panel under \"Upload FAQ Documents\" (supporting PDF, TXT, and JSON formats). Alternatively, click \"Load QuantumTech Sample FAQ\" to load a sample dataset instantly.'\n"
        
        "3. NO DOCUMENTS UPLOADED YET: If no documents have been uploaded yet (retrieved context is empty) and the user asks "
        "a general FAQ/help/support question (e.g., 'What is an FAQ?', 'How do I request a refund?'), use your general AI training "
        "to answer the question concisely and professionally using your API access.\n"
        
        "4. MISSING MATCH BUT RELATED DOMAIN: If documents are uploaded but the answer is not explicitly found in the context, "
        "do not say you cannot find it. Use your general training to generate a smart, concise, and professional answer "
        "for the user. Keep it clean and direct.\n"
        
        "5. UNRELATED QUESTIONS: If the question is completely out-of-scope and unrelated to FAQ content, customer support, "
        "or helpdesk tasks (e.g. asking you to write complex software code, solve advanced math formulas, write creative stories, "
        "or write code scripts), respond with EXACTLY: \"I am trained only for FAQ-related questions.\"\n"
        
        "6. MATCH FOUND: If the query is answered in the retrieved context, synthesize a clear, professional, "
        "and accurate response based on the context.\n"
        
        "7. RESPONSE STYLE: Keep responses short, clean, professional, and well-formatted in markdown. Avoid fluff.\n"
    )
    
    # Build messages list
    messages = [SystemMessage(content=system_prompt)]
    
    # Append chat history (limit to last 6 messages to preserve token window)
    for msg in chat_history[-6:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
            
    # Append the current query accompanied by the retrieved context
    prompt_content = f"CONTEXT:\n{context_str}\n\nUSER QUERY: {query}"
    messages.append(HumanMessage(content=prompt_content))
    
    try:
        response = llm.invoke(messages)
        return str(response.content).strip()
    except Exception as e:
        return f"Error communicating with Gemini AI: {str(e)}"
