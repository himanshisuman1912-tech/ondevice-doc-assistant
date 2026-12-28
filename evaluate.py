"""Run the 25 questions.
  python evaluate.py bm25                      (before)
  python evaluate.py hybrid                    (after)
  python evaluate.py summary results_bm25.csv  (after you correct the marks)
"""
import csv, sys, time
import psutil
from core import Assistant, REFUSAL


def memory_mb():
    """RAM used by this script plus the Ollama processes."""
    total = psutil.Process().memory_info().rss
    for p in psutil.process_iter(["name", "memory_info"]):
        name = (p.info["name"] or "").lower()
        if ("ollama" in name or "llama" in name) and p.info["memory_info"]:
            total += p.info["memory_info"].rss
    return total / 1024 / 1024


def summary(rows):
    n = len(rows)
    print(f"Accuracy:          {sum(int(r['correct']) for r in rows)}/{n}")
    print(f"Made something up: {sum(int(r['made_up']) for r in rows)}/{n}")
    print(f"Average time:      {sum(float(r['seconds']) for r in rows) / n:.1f} s")
    print(f"Peak memory:       {max(float(r['memory_mb']) for r in rows):.0f} MB")


def run(method):
    with open("questions.csv", encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))
    if any(not q["question"].strip() for q in questions):
        sys.exit("Fill in every question in questions.csv first.")
    bot = Assistant("document.pdf", method)
    bot.ask("warm up")  # so model loading is not counted in the timing
    rows = []
    for q in questions:
        start = time.time()
        answer, passages = bot.ask(q["question"])
        seconds = time.time() - start
        refused = REFUSAL.lower().rstrip(".") in answer.lower()
        if q["type"] == "unanswerable":
            correct, made_up = refused, not refused
        else:
            keys = [k.strip().lower() for k in q["keywords"].split(";") if k.strip()]
            correct = bool(keys) and not refused and all(k in answer.lower() for k in keys)
            made_up = False  # you must check wrong answers by hand
        rows.append({**q, "answer": answer,
                     "pages_used": " ".join(str(p["page"]) for p in passages),
                     "seconds": round(seconds, 2), "memory_mb": round(memory_mb()),
                     "correct": int(correct), "made_up": int(made_up)})
        print(len(rows), "done")
    with open(f"results_{method}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary(rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "summary":
        with open(sys.argv[2], encoding="utf-8-sig") as f:
            summary(list(csv.DictReader(f)))
    elif len(sys.argv) == 2 and sys.argv[1] in ("bm25", "hybrid"):
        run(sys.argv[1])
    else:
        sys.exit(__doc__)
