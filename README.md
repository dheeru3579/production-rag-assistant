Production RAG Assistant

Overview

A Retrieval-Augmented Generation (RAG) application built using Python, Gemini, ChromaDB, and PyPDF.

The system reads PDF documents, splits them into chunks, stores them in a vector database, retrieves relevant content based on user questions, and generates answers grounded in the retrieved context.

Features

* PDF Parsing
* Text Chunking
* Vector Database Storage (ChromaDB)
* Semantic Retrieval
* Gemini-Powered Answer Generation
* Source Chunk Display

Architecture

PDF → Chunking → ChromaDB → Retrieval → Gemini → Answer

Tech Stack

* Python
* Gemini API
* ChromaDB
* PyPDF
* python-dotenv

Concepts Demonstrated

* Retrieval-Augmented Generation (RAG)
* Embeddings
* Vector Databases
* Semantic Search
* Context Injection
* LLM Grounding

How to Run

1. Add your Gemini API key to .env
2. Place a PDF in data/sample.pdf
3. Run:python3 rag_assistant.py

4. Ask questions about the PDF

Future Improvements

* Multiple PDF Support
* Metadata Filtering
* Hybrid Search
* Reranking