"""OCR quality: character error rate (CER) of each OCR'd day vs the hand transcript (data/raw/transcripts.csv).

    python ocr_eval.py                                   # every photo, OCR_MODEL from env/default (cached)
    OCR_MODEL=qwen/qwen3-vl-235b-a22b-instruct python ocr_eval.py 2026-11-12*.jpg

Prints and saves numbers only, never text: the transcripts hold real names.
Caveat: transcripts sometimes add notes that are not on the photo, so CER is an upper bound.
"""
import csv
import json
import re
import sys
from collections import defaultdict

from ingest import OCR_MODEL, RAW, ROOT, ocr, photo_date


def flat(cells: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(cells)).casefold().strip()


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main(patterns: list[str]) -> None:
    truth = defaultdict(list)
    for r in csv.reader((RAW / "transcripts.csv").open(encoding="utf-8")):
        if r and re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", r[0]):
            d, m, y = r[0].split(".")
            truth[f"{y}-{m}-{d}"] += (r + [""] * 6)[2:6]
    photos = sorted({p for pat in patterns or ["*"] for p in (RAW / "photos").glob(pat)})
    days, cost = defaultdict(list), {"in": 0, "out": 0, "seconds": 0.0}
    for p in photos:
        page = ocr(p)
        for key in cost:
            cost[key] += page["_usage"].get(key, 0)
        if page.get("is_diary_page", True):
            days[photo_date(page, p)] += [c for r in page["rows"] if r["activity"] != "Нотатка"
                                          for c in (r["activity"], r["situation"], r["success"], r["difficulty"])]
    results, recalls = {}, {}
    for date, cells in sorted(days.items()):
        if date not in truth:
            results[date] = None  # OCR'd date not in transcripts: wrong date read, or a day never transcribed
            continue
        hyp, ref = flat(cells), flat(truth[date])
        results[date] = round(levenshtein(hyp, ref) / max(1, len(ref)), 3)
        # Word recall forgives reordering and the transcript's extra notes better than CER does.
        ref_words, hyp_words = set(re.findall(r"\w{3,}", ref)), set(re.findall(r"\w{3,}", hyp))
        recalls[date] = round(len(ref_words & hyp_words) / max(1, len(ref_words)), 3)
    scored = [v for v in results.values() if v is not None]
    summary = {"model": OCR_MODEL, "photos": len(photos), "days": len(results),
               "unmatched_dates": [d for d, v in results.items() if v is None],
               "cer_mean": round(sum(scored) / max(1, len(scored)), 3),
               "word_recall_mean": round(sum(recalls.values()) / max(1, len(recalls)), 3),
               "tokens": cost, "per_day": results, "word_recall": recalls}
    print(json.dumps(summary, indent=1))
    out = ROOT / "evals" / "ocr" / f"{OCR_MODEL.replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
