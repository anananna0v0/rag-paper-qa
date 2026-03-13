# 📄 Research Paper Q&A

A RAG (Retrieval-Augmented Generation) app that lets you upload a research paper (PDF) and ask questions about it in a conversational chat interface.

Built with LangChain, OpenAI, FAISS, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-latest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red)

---

## Demo

![demo](assets/demo.png)

---

## Features

- Upload any research paper in PDF format
- Ask specific questions and get answers grounded in the paper
- Follow-up questions supported via conversation memory
- Source chunks displayed for transparency
- Auto-detects summary queries and handles them separately

---

## How It Works

```
PDF upload
    ↓
Split into chunks (RecursiveCharacterTextSplitter)
    ↓
Convert to vectors (OpenAI Embeddings)
    ↓
Store in vector database (FAISS)
    ↓
User asks a question
    ↓
Retrieve relevant chunks (MMR search)
    ↓
Generate answer with conversation history (GPT-4o-mini + ConversationBufferMemory)
```

---

## LangChain Concepts Used

| Concept | Implementation |
|---|---|
| Document Loader | `PyMuPDFLoader` |
| Text Splitter | `RecursiveCharacterTextSplitter` |
| Embeddings | `OpenAIEmbeddings` |
| Vector Store | `FAISS` |
| Retriever | MMR search (`as_retriever`) |
| Chat Model | `ChatOpenAI` (gpt-4o-mini) |
| Prompt Template | `PromptTemplate` |
| Memory | `ConversationBufferMemory` |
| Chain | `ConversationalRetrievalChain` |

---

## Tech Stack

- [LangChain](https://www.langchain.com/)
- [OpenAI API](https://platform.openai.com/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io/)
- [PyMuPDF](https://pymupdf.readthedocs.io/)

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-paper-qa.git
cd rag-paper-qa
```

### 2. Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your OpenAI API key
Create a `.env` file in the project root:
```
OPENAI_API_KEY=your-api-key-here
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## Project Structure

```
rag-paper-qa/
├── app.py              # Streamlit UI
├── rag.py              # RAG pipeline logic
├── requirements.txt
├── .env                # API key (not committed)
├── .gitignore
└── README.md
```

---

## Known Limitations

- Optimized for specific questions, not full-paper summarization (summary queries are handled separately with a fallback approach)
- Meta-instructions like "make it shorter" have limited effect due to how the retrieval chain re-generates responses
- Re-indexing occurs on every new file upload, which may take a few seconds for large papers

---
