import argparse
import glob
import os
import re
from dataclasses import dataclass

import faiss
import numpy as np
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "openai/gpt-oss-120b"
SCORE_THRESHOLD = 0.35


@dataclass
class Chunk:
    source: str
    page: int
    text: str


def mask_pii(text: str) -> str:
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[REDACTED_EMAIL]", text)
    text = re.sub(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b", "[REDACTED_PHONE]", text)
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]", text)
    text = re.sub(r"\b(?:\d[ -]*?){13,16}\b", "[REDACTED_CARD]", text)
    return text


def load_and_chunk_pdfs(docs_dir: str, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*.pdf"))):
        source = os.path.basename(path)
        reader = PdfReader(path)
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue
            start = 0
            while start < len(raw_text):
                piece = raw_text[start : start + chunk_size].strip()
                if piece:
                    chunks.append(Chunk(source=source, page=page_idx, text=piece))
                start += max(1, chunk_size - overlap)
    return chunks


def build_index(chunks: list[Chunk], embedder: SentenceTransformer):
    texts = [c.text for c in chunks]
    emb = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def answer_query(
    query: str,
    chunks: list[Chunk],
    index: faiss.IndexFlatIP,
    embedder: SentenceTransformer,
    client: Groq,
    top_k: int = 4,
    threshold: float = SCORE_THRESHOLD,
) -> dict:
    clean_query = mask_pii(query)
    q_emb = embedder.encode([clean_query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, indices = index.search(q_emb, min(top_k, len(chunks)))

    best_score = float(scores[0][0]) if len(scores[0]) else 0.0
    if not chunks or best_score < threshold:
        return {
            "sanitized_query": clean_query,
            "best_score": round(best_score, 4),
            "refused": True,
            "answer": (
                f"Refused: top retrieval similarity ({best_score:.2f}) is below the "
                f"threshold ({threshold:.2f}). Insufficient grounded context found."
            ),
        }

    context_blocks = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        c = chunks[idx]
        context_blocks.append(f"[{c.source}, p. {c.page}] (score={float(score):.2f})\n{c.text}")

    system_prompt = (
        "You are a factual assistant. Answer using ONLY the provided context. "
        "Every factual claim must include citations in [source, page] format, e.g. [report.pdf, p. 2]. "
        "If the context does not contain the answer, state that clearly."
    )
    user_prompt = (
        "Context:\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {clean_query}"
    )

    completion = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    answer_text = completion.choices[0].message.content or ""

    return {
        "sanitized_query": clean_query,
        "best_score": round(best_score, 4),
        "refused": False,
        "answer": answer_text,
    }


def main():
    global GEN_MODEL
    parser = argparse.ArgumentParser(description="Groq RAG CLI with citations, refusal gate, and PII masking.")
    parser.add_argument("--docs", default="docs", help="Directory containing PDF files")
    parser.add_argument("--query", required=True, help="User question")
    parser.add_argument("--threshold", type=float, default=SCORE_THRESHOLD, help="Minimum similarity score")
    parser.add_argument("--model", default=GEN_MODEL, help="Groq model ID")
    args = parser.parse_args()

    GEN_MODEL = args.model
    chunks = load_and_chunk_pdfs(args.docs)
    if not chunks:
        raise SystemExit(f"No text extracted from PDFs in '{args.docs}'. Add at least one PDF first.")

    embedder = SentenceTransformer(EMBED_MODEL)
    index = build_index(chunks, embedder)
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    result = answer_query(args.query, chunks, index, embedder, client, threshold=args.threshold)
    print(f"Sanitized Query : {result['sanitized_query']}")
    print(f"Top Score       : {result['best_score']} (Refused: {result['refused']})")
    print("-" * 60)
    print(result["answer"])


if __name__ == "__main__":
    main()