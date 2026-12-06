# Local Document AI Assistant

## Overview

Local Document AI Assistant is a Python-based AI retrieval system that allows users to search PDF documents using natural language questions. Instead of manually reading through large documents, users can upload a PDF, ask a question, and receive the most relevant information from the document.

The application uses document chunking, trigram analysis, and cosine similarity scoring to locate relevant content and return concise answers. The system operates completely locally, helping users search documents without relying on external AI services or cloud-based storage.

## Features

- Load and process PDF documents
- Extract text automatically using PyPDF
- Create searchable document chunks
- Natural language question input
- Trigram-based text processing
- Cosine similarity retrieval
- Returns the most relevant sentences instead of entire document sections
- Runs locally with no internet connection required

## How It Works

1. The user loads a PDF document.
2. The application extracts text from each page.
3. The text is divided into overlapping chunks for better retrieval.
4. Trigrams and keywords are generated from the document.
5. User questions are converted into vectors.
6. Cosine similarity is used to identify the most relevant document content.
7. The top matching sentences are displayed to the user.



## Example Use Cases

- Student handbook lookup
- Employee handbook search
- Policy document retrieval
- Business report review
- Training manual search
- Research document assistance

## Limitations

- Uses trigram matching and cosine similarity instead of semantic embeddings.
- Retrieval quality depends on keyword overlap.
- Some responses may include extra context or partially relevant information.
- Not intended to replace review of important source documents.

## Future Improvements

- Add a graphical user interface (GUI)
- Support Word documents and text files
- Implement semantic embedding models
- Improve sentence ranking accuracy
- Export answers and search history

Business Applications AI Project

Moraine Park Technical College
