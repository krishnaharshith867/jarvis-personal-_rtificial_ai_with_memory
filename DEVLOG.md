## Day 1 — 21 May 2025

### What I built
- Full project structure
- PostgreSQL jarvis database
- memories table with full schema
- FastAPI server running

### Key decision
- Separated context_date from upload_date
  because a March bill uploaded in May belongs
  to March, not May. Most systems get this wrong.

### Research
- Read MemGPT, RAG, and PIM papers
- Identified the gap: no system handles
  multi-format data + auto extraction +
  decay ranking together
- Coined: Personal Information Entropy
- Wrote paper introduction and hypotheses

### One open question
- How accurately will Groq extract entities
  from noisy real-world documents like
  blurry bill screenshots?

## Day 2 — 22 May 2025

### What I built
- File upload API supporting 30+ file types
- Groq Vision for image description
- Groq LLaMA for entity extraction
- Qdrant vector embeddings for semantic search

### Key decision
- Store extracted text at upload time not query time
  because search must be instant

### What I learned
- Tesseract needs separate installation from pytesseract
- @ symbol in passwords breaks SQLAlchemy URLs
- Qdrant needs Docker running before FastAPI starts

### One open question
- How do we search across both PostgreSQL and Qdrant
  and combine results intelligently?