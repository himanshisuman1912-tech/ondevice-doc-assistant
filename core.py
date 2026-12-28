"""Local, evidence-grounded question answering over one PDF."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader

LLM = "qwen2.5:1.5b"
EMBED = "nomic-embed-text"
CHUNK_WORDS, OVERLAP, TOP_K = 180, 40, 4
REFUSAL = "Not found in the document."

SYSTEM = """You are an extractive document question-answering system.
Use ONLY the supplied passages. Do not use outside knowledge.
Find ONE sentence or short continuous excerpt that directly answers the question.
Copy the evidence EXACTLY, word for word, from a supplied passage.
Do not calculate, infer, combine facts, or substitute a related number.
If no exact supporting excerpt is present, return exactly:
{"answer":"Not found in the document.","evidence":"","page":null}
Otherwise return ONLY valid JSON with keys:
- answer: the exact copied evidence, without rewriting it
- evidence: the same exact copied text
- page: the integer page number shown immediately before that passage.
A percentage describing exam weightage is NOT attendance. A grade definition is NOT an attendance threshold.
Never select a number merely because it appears in the passages."""


def load_chunks(pdf_path):
    chunks = []
    for number, page in enumerate(PdfReader(pdf_path).pages, start=1):
        words = (page.extract_text() or "").split()
        for start in range(0, len(words), CHUNK_WORDS - OVERLAP):
            chunks.append({"page": number, "text": " ".join(words[start:start + CHUNK_WORDS])})
            if start + CHUNK_WORDS >= len(words):
                break
    if not chunks:
        raise ValueError("No text found. This PDF may be scanned images.")
    return chunks


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize(text):
    return " ".join(text.split())


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 32):
        vectors += ollama.embed(model=EMBED, input=texts[i:i + 32])["embeddings"]
    v = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(norms, 1e-12)


class Assistant:
    def __init__(self, pdf_path, method="hybrid"):
        self.method = method
        self.chunks = load_chunks(pdf_path)
        self.counts = [Counter(tokens(c["text"])) for c in self.chunks]
        self.avg_len = sum(sum(c.values()) for c in self.counts) / len(self.counts)
        self.doc_freq = Counter(w for c in self.counts for w in c)
        if method == "hybrid":
            key = hashlib.md5(Path(pdf_path).read_bytes()
                              + f"{CHUNK_WORDS}-{OVERLAP}-{EMBED}".encode()).hexdigest()
            cache = Path(".cache") / f"{key}.npy"
            if cache.exists():
                self.vectors = np.load(cache)
            else:
                self.vectors = embed(["search_document: " + c["text"] for c in self.chunks])
                cache.parent.mkdir(exist_ok=True)
                np.save(cache, self.vectors)

    def bm25(self, question, k1=1.5, b=0.75):
        n, scores = len(self.chunks), []
        for count in self.counts:
            length, score = sum(count.values()), 0.0
            for word in set(tokens(question)):
                tf = count[word]
                if tf:
                    df = self.doc_freq[word]
                    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                    score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / self.avg_len))
            scores.append(score)
        return scores

    def retrieve(self, question):
        keyword_scores = self.bm25(question)
        keyword = np.argsort(keyword_scores)[::-1]
        if self.method == "bm25":
            return [self.chunks[i] for i in keyword[:TOP_K]]
        meaning = np.argsort(self.vectors @ embed(["search_query: " + question])[0])[::-1]
        fused = Counter()
        for ranking in (keyword, meaning):
            for rank, i in enumerate(ranking):
                fused[int(i)] += 1 / (60 + rank)
        return [self.chunks[i] for i, _ in fused.most_common(TOP_K)]

    def ask(self, question):
        passages = self.retrieve(question)
        context = "\n\n".join(f"[page {p['page']}] {p['text']}" for p in passages)
        reply = ollama.chat(
            model=LLM,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"PASSAGES:\n{context}\n\nQUESTION: {question}"},
            ],
            options={"temperature": 0, "num_ctx": 4096},
        )
        raw = reply["message"]["content"].strip()
        # Small local models may wrap otherwise-valid JSON in Markdown fences.
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            data = None

        # Some small-model responses are plain text instead of the requested JSON.
        # Accept them only when the exact answer appears on exactly one retrieved page.
        if not isinstance(data, dict):
            plain_answer = normalize(raw).strip().strip('"').strip("'")
            if plain_answer and plain_answer != REFUSAL:
                matching_pages = {
                    p["page"] for p in passages
                    if plain_answer.casefold() in normalize(p["text"]).casefold()
                }
                if len(matching_pages) == 1:
                    page_number = next(iter(matching_pages))
                    return f"{plain_answer} (page {page_number})", passages
            return REFUSAL, passages

        answer = normalize(str(data.get("answer", "")))
        evidence = normalize(str(data.get("evidence", "")))
        page = data.get("page")
        # Require an actual page number and verbatim supporting evidence from that page.
        if not isinstance(page, int) or isinstance(page, bool):
            return REFUSAL, passages
        matched = next((p for p in passages
                        if p["page"] == page and evidence
                        and evidence in normalize(p["text"])), None)
        # The concise answer may be a verbatim part of the longer evidence excerpt.
        if (answer == REFUSAL or not answer or not matched
                or answer not in evidence):
            return REFUSAL, passages
        return f"{answer} (page {page})", passages
