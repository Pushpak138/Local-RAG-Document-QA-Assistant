
import logging
from typing import List, Dict, Any

from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from langchain_ollama import ChatOllama

# --------------------------------------------------
# Config
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# RAG Engine
# --------------------------------------------------

class RAGEngine:

    def __init__(self):

        # ---------------- Embeddings ----------------
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # ---------------- Local LLM (Ollama) ----------------
        self.llm = ChatOllama(
            model="qwen3:4b",
            base_url="http://localhost:11434",
            temperature=0.3,
            num_predict=1024
        )

        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

        # ---------------- Prompt ----------------
        self.prompt_template = """
You are a helpful assistant.
Answer the question ONLY using the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{input}

Answer:
"""

        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "input"]
        )

    # --------------------------------------------------
    # Create Vector Store
    # --------------------------------------------------

    def create_vectorstore(
        self,
        documents: List[Document],
        persist_directory: str = "./chroma_db"
    ) -> bool:

        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            split_docs = text_splitter.split_documents(documents)

            self.vectorstore = Chroma.from_documents(
                documents=split_docs,
                embedding=self.embeddings,
                persist_directory=persist_directory
            )

            logger.info(f"Vector store created with {len(split_docs)} chunks")
            return True

        except Exception as e:
            logger.error(f"Error creating vector store: {str(e)}")
            return False

    # --------------------------------------------------
    # Load Vector Store
    # --------------------------------------------------

    def load_vectorstore(self, persist_directory: str = "./chroma_db") -> bool:
        try:
            self.vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=self.embeddings
            )

            logger.info("Vector store loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return False

    # --------------------------------------------------
    # Create QA Chain
    # --------------------------------------------------

    def create_qa_chain(self):

        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")

        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.qa_chain = (
            {
                "context": self.retriever | format_docs,
                "input": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        logger.info("QA chain created successfully")

    # --------------------------------------------------
    # Query
    # --------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized")

        try:
            answer = self.qa_chain.invoke(question)

            logger.info(
                "RAG_CHAIN_OUTPUT | type=%s | length=%s | content=%r",
                type(answer).__name__,
                len(answer) if isinstance(answer, str) else "not-a-string",
                answer[:500] if isinstance(answer, str) else answer
            )

            docs = self.retriever.invoke(question)

            sources = [
                {
                    "content": doc.page_content[:200] + "...",
                    "metadata": doc.metadata
                }
                for doc in docs
            ]

            return {
                "answer": answer,
                "sources": sources
            }

        except Exception as e:
            logger.exception("Error processing query: %s", str(e))
            raise
