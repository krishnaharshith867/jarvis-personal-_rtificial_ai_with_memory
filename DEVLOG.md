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