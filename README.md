# RAG Guardrails with Groq

Retrieval-Augmented Generation (RAG) CLI pipeline built with FAISS, SentenceTransformers, and the Groq API.

## Features
- Grounded PDF question answering with `[source, page]` citations
- Similarity score threshold refusal gate (`SCORE_THRESHOLD = 0.35`)
- Input PII masking (`mask_pii`) for emails, phone numbers, SSNs, and card numbers
- 5-attack adversarial evaluation matrix in `guardrails.md`

## Quickstart
1. Activate `.venv` and install dependencies:
   `pip install pypdf sentence-transformers faiss-cpu groq`
2. Place PDF files inside `docs/`
3. Set `$env:GROQ_API_KEY` and run:
   `python rag.py --docs docs --query "Summarize this document"`