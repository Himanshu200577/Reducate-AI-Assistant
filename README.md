# Reducate AI Assistant – Local PDF Question Answering System

## Overview
The Reducate AI Assistant is a locally running AI-powered application that allows users to upload PDF documents and ask questions based on their content.

It uses Natural Language Processing (NLP), local Large Language Models (LLMs), and document processing techniques to understand PDF content and generate relevant answers.

## Features
- PDF document upload.
- Automatic PDF text extraction.
- AI-powered question answering.
- Local LLM integration using Ollama.
- Qwen 3 (1.7B) for answer generation.
- Interactive web interface using Streamlit.
- Runs locally without depending on cloud-based LLM APIs.

## Technology Stack
- **Programming Language:** Python
- **Frontend:** Streamlit
- **LLM Runtime:** Ollama
- **Language Model:** Qwen 3 (1.7B)
- **Embedding Model:** Nomic Embed Text
- **PDF Processing:** PyMuPDF

## Project Objective
To develop a lightweight, locally running AI assistant that helps users understand PDF documents and retrieve information through natural-language questions.

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Ensure Ollama is installed and the required models are downloaded.
5. Run the application using:

```bash
streamlit run app.py
```

## Project Status
First working version successfully implemented. Further improvements will include semantic search, document chunking, source page citations, and answer evaluation.

## Internship Assignment
Developed as part of the Reducate.ai AI Internship Assignment.
