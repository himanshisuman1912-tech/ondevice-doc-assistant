# On-device Document Assistant

Answers questions about one PDF and shows the pages used. No paid API, no cloud model.

## Setup (internet needed only once)
1. Install Python 3.10+ and Ollama (https://ollama.com/download)
2. `ollama pull qwen2.5:1.5b`
3. `ollama pull nomic-embed-text`
4. `pip install -r requirements.txt`
5. Put your PDF (40+ pages, with selectable text) here as `document.pdf`

## Run
`streamlit run app.py`

## Test
1. Fill `questions.csv`. `keywords` = words a correct answer must contain, split by `;`
2. `python evaluate.py bm25` (before)
3. `python evaluate.py hybrid` (after)
4. Read every answer, fix the `correct` and `made_up` columns, then run
   `python evaluate.py summary results_bm25.csv` (same for hybrid)

## How it works
PDF -> page-wise chunks -> search (BM25, or BM25 + embeddings) -> top 4 chunks -> local model -> answer + pages
