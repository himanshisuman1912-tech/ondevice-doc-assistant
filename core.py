"""Local question answering over one PDF, with page numbers."""
import hashlib, math, re
from collections import Counter
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader

LLM = "qwen2.5:1.5b"          # about 1.5 billion parameters, runs locally
EMBED = "nomic-embed-text"    # local embedding model, used only by "hybrid"
CHUNK_WORDS, OVERLAP, TOP_K = 180, 40, 4
REFUSAL = "Not found in the document."

SYSTEM = f"""You answer questions using ONLY the passages given.
Rules:
- If the passages do not contain the answer, reply exactly: {REFUSAL}
- Never use outside knowledge and never guess.
- Keep the answer short and end with the page, like (page 12)."""


def load_chunks(pdf_path):
    """Split each page into overlapping word chunks and remember the page."""
    chunks = []
    for number, page in enumerate(PdfReader(pdf_path).pages, start=1):
        words = (page.extract_text() or "").split()
        for start in range(0, len(words), CHUNK_WORDS - OVERLAP):
            chunks.append({"page": number,
                           "text": " ".join(words[start:start + CHUNK_WORDS])})
            if start + CHUNK_WORDS >= len(words):
                break
    if not chunks:
        raise ValueError("No text found. This PDF may be scanned images.")
    return chunks


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 32):
        vectors += ollama.embed(model=EMBED, input=texts[i:i + 32])["embeddings"]
    v = np.array(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Assistant:
    def __init__(self, pdf_path, method="hybrid"):
        self.method = method
        self.chunks = load_chunks(pdf_path)
        # Word counts for BM25 keyword search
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
        """Higher score = more (and rarer) question words in the chunk."""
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
        keyword = np.argsort(self.bm25(question))[::-1]
        if self.method == "bm25":
            return [self.chunks[i] for i in keyword[:TOP_K]]
        # Hybrid: merge keyword rank and meaning rank (reciprocal rank fusion)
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
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}],
            options={"temperature": 0, "num_ctx": 4096},
        )
        return reply["message"]["content"].strip(), passages
