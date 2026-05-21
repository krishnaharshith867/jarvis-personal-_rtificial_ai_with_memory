## Related Work — Gap Analysis

### MemGPT (Packer et al., 2023)
Introduced memory management for LLMs using a 
tiered storage model. Addresses within-session 
forgetting but does not handle multi-format personal 
data ingestion, entity extraction, or temporal 
relevance decay per memory type.

### Retrieval Augmented Generation (Lewis et al., 2020)
Proposed grounding LLM responses in retrieved 
documents. Effective for clean text corpora but 
not designed for heterogeneous personal data 
(PDFs, screenshots, voice notes). Treats all 
documents with equal relevance regardless of age 
or type.

### Personal Information Management (Jones, 2007)
Formally defined the personal information chaos 
problem. Predates LLMs and proposes no AI-powered 
solution. No semantic understanding or automatic 
organization.

### The Gap JARVIS Fills
Existing systems address memory and retrieval in 
isolation and under controlled conditions. None 
simultaneously handle heterogeneous personal document 
formats (PDF, PNG, JPG, DOCX, XLSX, plain text), 
perform automatic entity extraction without manual 
annotation, and apply a type-specific temporal 
relevance decay function where different memory types 
lose relevance at different rates. JARVIS introduces 
a unified personal memory architecture that treats 
an individual's scattered life data as a first-class 
knowledge base — ingesting any format, extracting 
structured meaning automatically, and continuously 
re-ranking memories based on type-aware decay so 
that the most contextually relevant information 
always surfaces first.

## Research Hypotheses

H1: Extraction quality at ingestion time directly 
determines retrieval precision. A memory system 
with poor extraction cannot be rescued by a 
better search algorithm.

H2: Retrieval-augmented answer generation using 
personal memory context produces significantly 
more accurate answers than either the LLM alone 
or raw search results alone.

H3: Type-specific temporal decay ranking produces 
higher retrieval precision than flat recency-based 
or random ranking for personal memory queries.

## Introduction

Every person today generates enormous amounts of 
personal information — bills, medical records, 
voice notes, screenshots, resumes, messages, and 
documents. This information is scattered across 
devices, applications, and formats with no unified 
system to organize, understand, or retrieve it.

Current solutions fail in different ways. Cloud 
storage systems like Google Drive index filenames 
but not meaning. Note-taking apps like Notion 
require manual organization. AI assistants like 
ChatGPT are stateless — they forget everything 
between sessions and have no access to personal 
life context. Retrieval systems built on RAG 
assume clean, pre-organized text corpora and 
cannot handle the heterogeneous, noisy nature of 
real personal data.

The result is what we call Personal Information 
Entropy — the state where a person's own data 
becomes inaccessible to them over time simply 
because no system understands it holistically.

We present JARVIS (Just A Rather Very Intelligent 
System), a personal AI memory operating system 
that addresses this gap. JARVIS ingests personal 
data in any format, automatically extracts 
structured entities using large language models, 
stores memories with semantic embeddings for 
natural language retrieval, and ranks memories 
using a type-specific temporal decay function 
that reflects how relevance changes differently 
for different kinds of personal information.

The main contributions of this work are:
1. A unified personal memory ingestion pipeline 
   supporting heterogeneous document formats
2. An automatic entity extraction architecture 
   using LLMs without manual annotation
3. A type-specific temporal relevance decay 
   function for personal memory ranking
4. An evaluation framework for personal memory 
   retrieval systems using real personal data