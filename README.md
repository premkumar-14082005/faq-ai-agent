# 🌌 AI-Powered Intelligent FAQ Assistant

An intelligent, futuristic FAQ assistant that provides semantic search capability and smart AI responses. Built with Python, Streamlit, LangChain, FAISS, and Google's Gemini API, this application features a premium dark glassmorphism ChatGPT-style interface with micro-animations, customizable filters, and document processing capabilities.

---

## 🌟 Key Features

- **Document Processing**: Direct text extraction and semantic ingestion support for **PDF**, **TXT**, and **JSON** files.
- **RAG Architecture (Retrieval-Augmented Generation)**: Uses **LangChain** and **FAISS** vector store for indexing and retrieving relevant context passages with high efficiency.
- **Google Gemini API Synthesis**: Answers are formulated by `gemini-1.5-flash` ensuring responses are short, clean, professional, and factual.
- **Domain Guardrails**: Automatic checking of query relevance. If a question is out of scope (e.g. general code generation or math tasks), the bot politely declines with: *"I am trained only for FAQ-related questions."*
- **Dynamic Category Filtering**: Dynamically extracts category metadata from files and lets users filter searches by specific topics (e.g. Technology, Billing, Support).
- **Premium Futuristic UI**: Custom theme overrides featuring glassmorphism elements, radial neon gradients, sliding message transitions, and animated pulsing dots indicating response retrieval status.
- **Quick-Action Suggestions**: Clickable suggestion button cards that automatically trigger semantic QA searches based on ingested content.
- **Session Memory**: Uses Streamlit session states to preserve chatbot history and conversation flow.
- **Local Database Caching**: Vector store index caches to disk at `faiss_db/`, loading instantly on startup.

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit, Custom HTML/CSS
- **AI Core / LLM**: Google Gemini API (`google-generativeai` & `langchain-google-genai`)
- **Semantic Engine**: LangChain (Document Loader, Text Splitter, Embeddings Wrapper)
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Document Parsers**: PyPDF (PDF text extractor), Python built-in JSON/Text utilities
- **Environment**: Python (with `dotenv` configuration management)

---

## 🚀 Installation & Local Setup

### 1. Prerequisites
Ensure you have **Python 3.9 to 3.12** installed on your system.

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/ai-faq-assistant.git
cd ai-faq-assistant
```

### 3. Setup Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure API Key
Get your Google Gemini API Key from [Google AI Studio](https://aistudio.google.com/). 

Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=YOUR_ACTUAL_API_KEY_HERE
```
*Note: The application will also fall back to a secure password field in the sidebar if no `.env` file is present.*

---

## ⚙️ Running the Application

Launch the Streamlit web server locally:
```bash
streamlit run app.py
```
This will open the application in your default web browser (typically at `http://localhost:8501`).

---

## 📂 Project Structure

```
ai-faq-assistant/
├── .env                  # Configuration variables & secrets (ignored by Git)
├── .gitignore            # Version control excludes
├── requirements.txt      # Dependency package definitions
├── app.py                # Main Streamlit application and layout configuration
├── README.md             # Project documentation
├── data/
│   └── sample_faq.json   # Pre-configured demo FAQ dataset
├── assets/
│   └── style.css         # Custom futuristic CSS styling
└── utils/
    ├── __init__.py
    ├── document_processor.py  # PDF, TXT, and JSON parsing and chunking
    ├── vector_store.py        # FAISS database instantiation and querying
    └── gemini_helper.py       # Gemini API, Prompt layout, and Guardrail logic
```

---

## ☁️ Deployment Instructions

### A. Deploy to GitHub

1. Initialize git and commit files:
   ```bash
   git init
   git add .
   git commit -m "Initial commit of AI FAQ Assistant"
   ```
2. Create a repository on GitHub and link the remote URL:
   ```bash
   git remote add origin https://github.com/your-username/ai-faq-assistant.git
   git branch -M main
   git push -u origin main
   ```
   *(Ensure `.env` is NOT uploaded; verify your `.gitignore` is working!)*

### B. Deploy to Streamlit Community Cloud

1. Log into [Streamlit Share](https://share.streamlit.io/) with your GitHub account.
2. Click **New app**.
3. Select your repository, branch (`main`), and path to the main file (`app.py`).
4. Click **Advanced settings...** before deploying.
5. In the **Secrets** textbox, paste your Google API key:
   ```toml
   GEMINI_API_KEY = "your_actual_api_key_here"
   ```
6. Click **Deploy**. Streamlit Cloud will build the requirements, load secrets, and run the app.

---

## 📸 Interface Screenshots

*(Aesthetics preview of the premium dark glassmorphism layout)*
- **Control Panel Sidebar**: Key overrides, multi-format uploaders, category selectors, database reset.
- **Main Chat Workspace**: Radiant glowing gradients, slide-in user bubbles, deep-charcoal assistant bubbles, pulsing loader, quick suggestion chips.

---

## 🔮 Future Improvements

1. **Hybrid Keyword Search**: Combine BM25 keyword matching with dense vector retrieval (FAISS) to get better keyword lookups.
2. **Context-aware Conversational History**: Implement summary-based memory strategies for very long chat sessions.
3. **Admin Dashboard**: A secure tab allowing administrators to edit loaded FAQs, write custom answers, and track query analytics.
4. **Multilingual Ingestion**: Add machine translation support to read documents and answer queries in over 40 languages.
