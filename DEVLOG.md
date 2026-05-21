## Day 1 — 21 May 2025

### What I built
- Full project structure
- PostgreSQL database with memories table
- FastAPI server running

### One decision I made and why
- Separated context_date from upload_date because
  a March bill uploaded in May should be remembered
  as March, not May

### One thing I learned
- Alembic tracks database changes like Git tracks code

### One open question
- How will Groq extract entities accurately from
  messy real-world documents?