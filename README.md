# Local RAG Document Q&A Assistant

A browser-based Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions using a locally running AI model.

## Features

- Upload PDF, DOCX, XLSX and XLS documents.
- Ask questions about uploaded documents.
- Generate answers using a local LLM.
- Retrieve relevant document context using vector search.
- Display source snippets with answers.
- Maintain separate document sessions.

## Tech Stack

- **Backend:** Python, FastAPI, LangChain
- **LLM:** Qwen3 4B via Ollama
- **Embeddings:** BAAI/bge-small-en-v1.5
- **Vector Database:** ChromaDB
- **Frontend:** HTML, CSS, JavaScript

## Prerequisites

Install the following:

1. Python 3.13
2. [Ollama](https://ollama.com/download)
3. Git

## Step 1: Clone the Repository

Open Command Prompt:

```cmd
git clone https://github.com/Pushpak138/Local-RAG-Document-QA-Assistant.git

cd Local-RAG-Document-QA-Assistant
```

## Step 2: Create a Virtual Environment

```cmd
python -m venv .venv
```

Activate it:

```cmd
.venv\Scripts\activate
```

## Step 3: Install Dependencies

```cmd
python -m pip install --upgrade pip

pip install -r requirements.txt
```

## Step 4: Download the AI Model

Make sure Ollama is installed and running.

Download Qwen3 4B:

```cmd
ollama pull qwen3:4b
```

Verify the model:

```cmd
ollama list
```

## Step 5: Start the Backend

From the project root directory:

```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend API:

http://127.0.0.1:8000

API Documentation:

http://127.0.0.1:8000/docs

Keep this terminal running.

## Step 6: Start the Frontend

Open a second Command Prompt and navigate to the project folder.

```cmd
cd Local-RAG-Document-QA-Assistant\frontend
```

Start the frontend server:

```cmd
python -m http.server 5500
```

Open the application in your browser:

http://127.0.0.1:5500

## Project Structure

```text
Local-RAG-Document-QA-Assistant/
│
├── backend/
│   ├── main.py
│   ├── document_processor.py
│   └── rag_engine.py
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── styles.css
│
├── requirements.txt
├── README.md
├── sample.txt
└── test_rag.py
```

## How It Works

1. Upload documents through the web interface.
2. The backend extracts and processes document content.
3. Text is divided into smaller chunks.
4. Embeddings are generated using BGE.
5. ChromaDB stores the document vectors.
6. Relevant context is retrieved when a user asks a question.
7. Qwen3 4B generates an answer using the retrieved context.

## Note

- Ollama must be running before using the application.
- The Qwen3 4B model must be downloaded locally.
- This project is designed for local execution.
- Initial model and embedding downloads require an internet connection.

## Author

**Pushpak Gangad**

GitHub: https://github.com/Pushpak138
