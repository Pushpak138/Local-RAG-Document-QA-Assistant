\# Local RAG Document Q\&A Assistant



A browser-based document question-answering application built using Retrieval-Augmented Generation (RAG). Upload documents and ask questions about their content using a locally running AI model.



\## Features



\- Upload PDF, DOCX, XLSX and XLS documents.

\- Ask questions about uploaded documents.

\- Generate answers using a local LLM.

\- Retrieve relevant document context using vector search.

\- Display source snippets with answers.

\- Maintain separate document sessions.



\## Tech Stack



\*\*Backend:\*\* Python, FastAPI, LangChain  

\*\*LLM:\*\* Qwen3 4B via Ollama  

\*\*Embeddings:\*\* BAAI/bge-small-en-v1.5  

\*\*Vector Database:\*\* ChromaDB  

\*\*Frontend:\*\* HTML, CSS, JavaScript



\## Requirements



\- Python

\- Ollama

\- Qwen3 4B model



Download the model:



```bash

ollama pull qwen3:4b

