
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import shutil
import os
import uuid
from datetime import datetime
import logging

from .document_processor import DocumentProcessor
from .rag_engine import RAGEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Local RAG API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
doc_processor = DocumentProcessor()

# Store session data and separate RAG engines
sessions = {}
rag_engines = {}


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str


class UploadResponse(BaseModel):
    message: str
    session_id: str
    documents_processed: int


@app.get("/")
async def root():
    return {"message": "Local RAG API", "status": "running"}


@app.post("/upload", response_model=UploadResponse)
async def upload_files(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    try:
        session_id = str(uuid.uuid4())
        all_documents = []

        session_dir = f"./uploads/{session_id}"
        os.makedirs(session_dir, exist_ok=True)

        # Process uploaded files
        for file in files:
            if file.filename:
                file_extension = os.path.splitext(file.filename)[1].lower()

                if file_extension not in [".pdf", ".docx", ".xlsx", ".xls"]:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file type: {file_extension}"
                    )

                documents = doc_processor.process_uploaded_file(file)
                all_documents.extend(documents)

                file_path = os.path.join(session_dir, file.filename)

                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

        if not all_documents:
            raise HTTPException(
                status_code=400,
                detail="No text could be extracted from uploaded files"
            )

        # Create a separate RAG engine for this session
        vectorstore_dir = f"./vectorstores/{session_id}"

        session_engine = RAGEngine()

        success = session_engine.create_vectorstore(
            all_documents,
            vectorstore_dir
        )

        if not success:
            raise HTTPException(
                status_code=500,
                detail="Failed to create vector store"
            )

        session_engine.create_qa_chain()

        # Save session engine
        rag_engines[session_id] = session_engine

        # Save session information
        sessions[session_id] = {
            "id": session_id,
            "created_at": datetime.now(),
            "document_count": len(all_documents),
            "vectorstore_dir": vectorstore_dir
        }

        return UploadResponse(
            message=f"Successfully processed {len(files)} files",
            session_id=session_id,
            documents_processed=len(all_documents)
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    try:
        if not request.session_id:
            raise HTTPException(
                status_code=400,
                detail="No session ID provided. Please upload documents first."
            )

        session_id = request.session_id

        # Get this session's own RAG engine
        session_engine = rag_engines.get(session_id)

        # Load vectorstore if engine is not in memory
        if session_engine is None:
            vectorstore_dir = f"./vectorstores/{session_id}"

            if not os.path.exists(vectorstore_dir):
                raise HTTPException(
                    status_code=404,
                    detail="Session not found"
                )

            session_engine = RAGEngine()

            success = session_engine.load_vectorstore(vectorstore_dir)

            if not success:
                raise HTTPException(
                    status_code=404,
                    detail="Could not load session vector store"
                )

            session_engine.create_qa_chain()

            rag_engines[session_id] = session_engine

            if session_id not in sessions:
                sessions[session_id] = {
                    "id": session_id,
                    "loaded_from_disk": True,
                    "vectorstore_dir": vectorstore_dir
                }

        # Process query using the correct session engine
        result = session_engine.query(request.question)

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=session_id
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}")
async def get_session_info(session_id: str):
    if session_id in sessions:
        session_info = sessions[session_id].copy()

        if "created_at" in session_info:
            session_info["created_at"] = session_info["created_at"].isoformat()

        return session_info

    raise HTTPException(
        status_code=404,
        detail="Session not found"
    )


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    try:
        # Remove session and its RAG engine
        sessions.pop(session_id, None)
        rag_engines.pop(session_id, None)

        # Delete vector store
        vectorstore_dir = f"./vectorstores/{session_id}"

        if os.path.exists(vectorstore_dir):
            shutil.rmtree(vectorstore_dir)

        # Delete uploaded files
        upload_dir = f"./uploads/{session_id}"

        if os.path.exists(upload_dir):
            shutil.rmtree(upload_dir)

        return {
            "message": f"Session {session_id} deleted successfully"
        }

    except Exception as e:
        logger.error(f"Delete error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    os.makedirs("./uploads", exist_ok=True)
    os.makedirs("./vectorstores", exist_ok=True)

    uvicorn.run(app, host="127.0.0.1", port=8000)
