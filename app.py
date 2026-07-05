import os
import json
import streamlit as st
from dotenv import load_dotenv
from utils.document_processor import process_uploaded_file
from utils.vector_store import (
    build_vector_store,
    load_local_vector_store,
    get_relevant_context,
    clear_local_vector_store
)
from utils.gemini_helper import generate_faq_response

# 1. Page Config and Styling Setup
st.set_page_config(
    page_title="AI-Powered Intelligent FAQ Assistant",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# Load custom CSS
css_path = os.path.join("assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    st.warning("Custom CSS assets/style.css not found. Running with default styles.")

# 2. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "🌌 **Welcome to the Quantum Intelligent FAQ Assistant.**\n\nI can answer questions based on your uploaded documentation. Please upload text, PDF, or JSON FAQ files in the control panel to feed my knowledge base, or test my system using the pre-loaded sample dataset!"
        }
    ]

if "documents" not in st.session_state:
    st.session_state.documents = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "suggestion_clicked" not in st.session_state:
    st.session_state.suggestion_clicked = None

# 3. Sidebar Configuration Panel
st.sidebar.markdown("# 🌌 FAQ Control Panel")
st.sidebar.markdown("Configure settings, upload knowledge files, and manage your vector index.")

st.sidebar.markdown("---")

# API Key Management
env_api_key = os.getenv("GEMINI_API_KEY", "")
# Strip quotes if they were added in .env file
if env_api_key.startswith('"') and env_api_key.endswith('"'):
    env_api_key = env_api_key[1:-1]
elif env_api_key.startswith("'") and env_api_key.endswith("'"):
    env_api_key = env_api_key[1:-1]

api_key = st.sidebar.text_input(
    "Google Gemini API Key",
    value=env_api_key,
    type="password",
    help="Enter your Google Generative AI API Key. If set in .env, it loads automatically."
)

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["GEMINI_API_KEY"] = api_key
    
    # Try to load existing local FAISS database on start if not already in session state
    if st.session_state.vector_store is None:
        local_vs = load_local_vector_store(api_key)
        if local_vs:
            st.session_state.vector_store = local_vs
            st.sidebar.success("Loaded vector database index from disk.")
else:
    st.sidebar.warning("⚠️ Gemini API Key is missing. Please configure it to enable the assistant.")

st.sidebar.markdown("---")

# File Upload Support
st.sidebar.markdown("### 📂 Upload FAQ Documents")
uploaded_files = st.sidebar.file_uploader(
    "Support formats: PDF, TXT, JSON",
    type=["pdf", "txt", "json"],
    accept_multiple_files=True
)

# Process newly uploaded files
if uploaded_files:
    if not api_key:
        st.sidebar.error("Please configure your API Key before processing files.")
    else:
        new_docs = []
        for file in uploaded_files:
            if file.name not in st.session_state.processed_files:
                try:
                    file_bytes = file.read()
                    docs = process_uploaded_file(file.name, file_bytes)
                    new_docs.extend(docs)
                    st.session_state.processed_files.add(file.name)
                except Exception as e:
                    st.sidebar.error(f"Error parsing {file.name}: {e}")
        
        if new_docs:
            st.session_state.documents.extend(new_docs)
            with st.sidebar.spinner("Generating embeddings & updating FAISS index..."):
                try:
                    st.session_state.vector_store = build_vector_store(
                        st.session_state.documents, 
                        api_key
                    )
                    st.sidebar.success(f"Successfully processed {len(new_docs)} content chunks!")
                except Exception as e:
                    st.sidebar.error(f"Error building vector store: {e}")

# Sample Data Loader
if st.sidebar.button("⚡ Load QuantumTech Sample FAQ", help="Load pre-configured sample JSON FAQ data for testing."):
    if not api_key:
        st.sidebar.error("Please configure your API Key first.")
    else:
        sample_path = os.path.join("data", "sample_faq.json")
        if os.path.exists(sample_path):
            try:
                with open(sample_path, "r", encoding="utf-8") as f:
                    sample_bytes = f.read().encode("utf-8")
                
                # Check if already processed to avoid duplication
                sample_name = "sample_faq.json"
                if sample_name not in st.session_state.processed_files:
                    docs = process_uploaded_file(sample_name, sample_bytes)
                    st.session_state.documents.extend(docs)
                    st.session_state.processed_files.add(sample_name)
                    
                    with st.sidebar.spinner("Generating embeddings for sample FAQ..."):
                        st.session_state.vector_store = build_vector_store(
                            st.session_state.documents, 
                            api_key
                        )
                    st.sidebar.success("Pre-loaded sample FAQ databases successfully!")
                else:
                    st.sidebar.info("Sample FAQ is already loaded in the active index.")
            except Exception as e:
                st.sidebar.error(f"Failed to load sample FAQ: {e}")
        else:
            st.sidebar.error("Sample JSON file not found at data/sample_faq.json.")

# Show Loaded Files
if st.session_state.processed_files:
    st.sidebar.markdown("#### Loaded Sources:")
    for fn in st.session_state.processed_files:
        st.sidebar.markdown(f"- `{fn}`")

st.sidebar.markdown("---")

# FAQ Category Filter
category_filter = "All"
if st.session_state.documents:
    categories = set()
    for doc in st.session_state.documents:
        cat = doc.metadata.get("category", "General")
        categories.add(cat)
    categories_list = sorted(list(categories))
    
    st.sidebar.markdown("### 🔍 Filter FAQ Knowledge")
    category_filter = st.sidebar.selectbox(
        "Display answers matching category:",
        ["All"] + categories_list,
        help="Filters document retrieval to matching categories only."
    )

st.sidebar.markdown("---")

# Reset & Clear Actions
st.sidebar.markdown("### 🧹 Database & Conversation Maintenance")
col_clear_history, col_clear_db = st.sidebar.columns(2)

with col_clear_history:
    if st.button("Reset Chat", help="Clear conversation chat history."):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Conversation history cleared. How can I assist you with your FAQs today?"
            }
        ]
        st.rerun()

with col_clear_db:
    # Wrap in st.container with clear-chat-btn custom CSS wrapper class
    st.markdown('<div class="clear-chat-btn">', unsafe_allow_html=True)
    if st.button("Wipe DB", help="Clear all loaded documents and FAISS database."):
        st.session_state.documents = []
        st.session_state.processed_files = set()
        st.session_state.vector_store = None
        clear_local_vector_store()
        st.sidebar.info("Vector database and uploaded files cleared.")
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# 4. Main Panel UI Design
st.markdown('<div class="glowing-title">AI-Powered Intelligent FAQ Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="glowing-subtitle">Futuristic semantic search combined with Google Gemini AI for instant QA response synthesis.</div>', unsafe_allow_html=True)

# Define suggestion click callback
def select_suggestion(text):
    st.session_state.suggestion_clicked = text

# Show Suggestion Buttons if Chat has just started and DB is loaded
if len(st.session_state.messages) <= 1 and st.session_state.documents:
    st.markdown("### Quick FAQ Inquiries")
    st.markdown("Select one of the sample inquiries below to query the active FAQ knowledge base:")
    
    # Custom suggestion layout using columns
    cols = st.columns(3)
    
    # We select 3 logical suggestions depending on what files are loaded
    suggestions = [
        "What is the QuantumTech HyperDrive Cloud?",
        "Are my quantum vaults secure?",
        "How do I upgrade my sector bandwidth?"
    ]
    
    # If the user uploaded custom files, let's pull 3 sample questions from their files
    custom_qs = []
    for doc in st.session_state.documents:
        lines = doc.page_content.split("\n")
        for line in lines:
            if line.startswith("Question:"):
                q = line.replace("Question:", "").strip()
                if q and q not in custom_qs:
                    custom_qs.append(q)
        if len(custom_qs) >= 3:
            break
            
    if custom_qs:
        # Pad with defaults if less than 3
        while len(custom_qs) < 3:
            custom_qs.append(suggestions[len(custom_qs)])
        suggestions = custom_qs[:3]
        
    for idx, text in enumerate(suggestions):
        with cols[idx]:
            # CSS pill styling class is suggestion-pill
            st.button(
                text,
                key=f"suggest_{idx}",
                on_click=select_suggestion,
                args=(text,),
                use_container_width=True
            )

# Render Chat History
for msg in st.session_state.messages:
    avatar_char = "🤖" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar_char):
        st.markdown(msg["content"])

# Check if a suggestion was clicked to run query
active_query = None
if st.session_state.suggestion_clicked:
    active_query = st.session_state.suggestion_clicked
    st.session_state.suggestion_clicked = None  # Reset state

# Check for User Text Input
chat_input = st.chat_input("Enter your FAQ query...")
if chat_input:
    active_query = chat_input

# 5. Question Answering Flow
if active_query:
    # 1. Append User Message
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_query)
        
    # 2. Process query with AI and Vector Store
    if not api_key:
        with st.chat_message("assistant", avatar="🤖"):
            error_msg = "⚠️ **API Key Missing**: Please enter your Google Gemini API Key in the sidebar control panel to generate responses."
            st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
    else:
        # Show avatar bubble and custom typing dots
        with st.chat_message("assistant", avatar="🤖"):
            # Render custom typing indicator placeholder
            typing_placeholder = st.empty()
            typing_placeholder.markdown(
                '''
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
                ''',
                unsafe_allow_html=True
            )
            
            # Fetch Context from Vector Store
            retrieved_docs = []
            if st.session_state.vector_store:
                # Get more than k=4 results to handle post-filtering by category in Python
                raw_retrieved = get_relevant_context(
                    st.session_state.vector_store, 
                    active_query, 
                    k=15
                )
                
                # Filter results by category if selected
                if category_filter != "All":
                    retrieved_docs = [
                        doc for doc in raw_retrieved 
                        if doc.metadata.get("category") == category_filter
                    ]
                else:
                    retrieved_docs = raw_retrieved
                
                # Select top 4 relevant context pieces to fit into LLM context window
                retrieved_docs = retrieved_docs[:4]
            
            # Generate FAQ Assistant response
            response = generate_faq_response(
                query=active_query,
                retrieved_docs=retrieved_docs,
                chat_history=st.session_state.messages[:-1], # History excluding current user msg
                api_key=api_key
            )
            
            # Swap placeholder with real text response
            typing_placeholder.markdown(response)
            
            # Append Assistant Message to History
            st.session_state.messages.append({"role": "assistant", "content": response})
            
            # Re-run page to refresh chat layout properly
            st.rerun()
