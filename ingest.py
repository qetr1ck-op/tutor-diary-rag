"""Step 1: raw diary documents -> anonymized, normalized, deduplicated chunks + manifest.

    python ingest.py

Inputs (data/raw, gitignored, real names):
  days/YYYY-MM-DD.md     text-only days (from prepare.py)
  weekly/YYYY-Www.docx   weekly reports (from prepare.py)
  photos/*.jpg           handwritten daily pages -> OCR (vision LLM, cached in raw/ocr_cache)
Outputs (committed, anonymized):
  data/corpus/<doc_id>.md   data/chunks.jsonl   data/manifest.json
"""
import base64
import difflib
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import tiktoken
from charset_normalizer import from_bytes
from docx import Document
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
PIPELINE_VERSION = "ingest-v1"
OCR_MODEL = os.getenv("OCR_MODEL", "google/gemini-3.7-flash")
OCR_PROMPT = "ocr_v1"
FIXED_TOKENS, FIXED_OVERLAP = 200, 40   # baseline for the chunking comparison
MAX_SECTION_TOKENS = 400                # weekly sections above this get split by paragraph
ENC = tiktoken.get_encoding("cl100k_base")

# Canonical subject for metadata filters; the tutor abbreviates the same lesson in many ways
# ("Матем", "3. Фіз-ра", "Снід."). Order matters: "укрит" (shelter) must win over "укр" (Ukrainian).
SUBJECTS = [(r"укрит|тривог", "shelter"), (r"((цік|інд|з)\.?\s*)?матем", "math"), (r"(розмовна\s)?англ", "english"),
            (r"укр|у/м|мова", "ukrainian"), (r"психол|психіатр", "therapy"), (r"стадіон", "pe"),
            (r"ядс|я\.?\s?д\.?\s?с", "yds"), (r"чит", "reading"), (r"ф-?ра|фіз|плав|гімн", "pe"),
            (r"танц|хореогр", "dance"), (r"муз", "music"), (r"мист|малюв|ліпл", "art"), (r"етик|хр\.?\s?ет", "ethics"),
            (r"інформ", "it"), (r"stem", "stem"), (r"снід|обід|їдальн", "meal"), (r"перерв", "break"),
            (r"прогул", "walk"), (r"екскурс", "excursion"), (r"навч|д/з", "study"), (r"соц", "social"),
            (r"аба|aba", "therapy")]


def n_tokens(text: str) -> int:
    return len(ENC.encode(text))


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def subject_of(activity: str) -> str:
    a = re.sub(r"^[\d\s.)\-–]+", "", activity.casefold())   # "3. Фіз-ра" -> "фіз-ра"
    return next((v for pattern, v in SUBJECTS if re.match(pattern, a)), "other")


# ---------------------------------------------------------------- extract

def day_markdown(date: str, weekday: str, rows: list[dict]) -> str:
    """One day as a markdown table; shared by text days (prepare.py) and OCR days."""
    cell = lambda s: " ".join((s or "").split()).replace("|", "/")
    lines = [f"# Щоденник {date}, {weekday}", "",
             "| Урок / Діяльність | Ситуація | Успіхи | Труднощі |", "|---|---|---|---|"]
    lines += [f"| {cell(r['activity'])} | {cell(r['situation'])} | {cell(r['success'])} | {cell(r['difficulty'])} |"
              for r in rows]
    return "\n".join(lines) + "\n"


def read_text(path: Path) -> str:
    return str(from_bytes(path.read_bytes()).best()).lstrip("﻿")


def extract_docx(path: Path) -> str:
    """Body in document order: headings -> #, numbered lists -> 1., tables -> | rows |."""
    doc = Document(path)
    out, n = [], 0
    paragraphs = {p._p: p for p in doc.paragraphs}
    tables = {t._tbl: t for t in doc.tables}
    for el in doc.element.body.iterchildren():
        if el in tables:
            for row in tables[el].rows:
                out.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
            continue
        p = paragraphs.get(el)
        if p is None or not p.text.strip():
            continue
        style = p.style.name
        if style == "Title":
            out.append(f"# {p.text}")
        elif style.startswith("Heading"):
            out.append("#" * (int(style.split()[-1]) + 1) + f" {p.text}")
        elif style == "List Number":
            n += 1
            out.append(f"{n}. {p.text}")
            continue
        else:
            out.append(p.text)
        n = 0
    return "\n\n".join(out)


WEEKDAYS = ["Понеділок", "Вівторок", "Середа", "Четвер", "П'ятниця", "Субота", "Неділя"]
MONTHS_GEN = ["січня", "лютого", "березня", "квітня", "травня", "червня", "липня", "серпня", "вересня", "жовтня",
              "листопада", "грудня"]


COLUMNS = ("activity", "situation", "success", "difficulty")


def ocr(path: Path) -> dict:
    """Vision LLM -> {"is_diary_page", "date", "rows"}, rows always with all 4 columns (models drop empty ones)."""
    page = ocr_raw(path)
    page["rows"] = [{c: str(r.get(c) or "") for c in COLUMNS} for r in page.get("rows") or [] if isinstance(r, dict)]
    return page


def ocr_raw(path: Path) -> dict:
    """One vision LLM call, cached by model + prompt + image hash."""
    data = path.read_bytes()
    cache = RAW / "ocr_cache" / f"{OCR_MODEL.replace('/', '_')}__{OCR_PROMPT}__{sha(data)[:16]}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    prompt = (ROOT / "prompts" / f"{OCR_PROMPT}.md").read_text(encoding="utf-8")
    b64 = base64.b64encode(data).decode()
    started = time.perf_counter()
    for attempt in range(2):
        text, usage, finish = ocr_call(prompt, b64)
        try:
            result = json.loads(text.strip().removeprefix("```json").removesuffix("```"))
            break
        except json.JSONDecodeError:
            if attempt:
                raise RuntimeError(f"OCR returned broken JSON twice for {path.name} (finish={finish})")
    result["_usage"] = {"model": OCR_MODEL, "in": usage[0], "out": usage[1],
                        "seconds": round(time.perf_counter() - started, 1)}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def ocr_call(prompt: str, b64: str) -> tuple[str, tuple[int, int], str]:
    """-> (text, (tokens in, tokens out), finish reason). 16k output: reasoning models spend hidden thinking
    tokens from the same budget, and 4k truncated a dense page."""
    if ":" in OCR_MODEL and "/" not in OCR_MODEL:  # "qwen3-vl:8b" is an Ollama tag, "google/..." is OpenRouter
        # Native API: the OpenAI-compatible one cannot turn off thinking, and qwen3-vl then thinks until max tokens.
        body = {"model": OCR_MODEL, "stream": False, "format": "json", "think": False,
                "options": {"temperature": 0, "num_predict": 16384, "num_ctx": 20480},
                "messages": [{"role": "user", "content": prompt, "images": [b64]}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        return (resp["message"]["content"], (resp.get("prompt_eval_count", 0), resp.get("eval_count", 0)),
                resp.get("done_reason", ""))
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], timeout=180)
    resp = client.chat.completions.create(
        model=OCR_MODEL, temperature=0, max_tokens=16384, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url",
                                               "image_url": {"url": "data:image/jpeg;base64," + b64}}]}])
    return (resp.choices[0].message.content or "", (resp.usage.prompt_tokens, resp.usage.completion_tokens),
            resp.choices[0].finish_reason)


def photo_date(page: dict, path: Path) -> str:
    """The date written on the page if it is plausible, else the file date.
    The photo is taken the same evening or up to a few days later; a handwritten date read 2 months
    off ("15/9" -> "12.11") is an OCR error, not a real date."""
    taken = date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", path.name).group())
    m = re.match(r"(\d{1,2})\D(\d{1,2})", page.get("date") or "")
    try:
        written = date(taken.year, int(m[2]), int(m[1])) if m else None
    except ValueError:
        written = None
    ok = written and timedelta(0) <= taken - written <= timedelta(days=4)
    return (written if ok else taken).isoformat()


# ---------------------------------------------------------------- anonymize

def load_names() -> tuple[dict, set]:
    raw = json.loads((RAW / "names.json").read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}, set(raw.get("_allow", []))


def anonymizer():
    names, allow = load_names()
    keys = sorted(names, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w'’ʼ])(" + "|".join(map(re.escape, keys + [k.upper() for k in keys])) + r")(?![\w'’ʼ])")
    pseudonyms = set(names.values())

    def anonymize(text: str) -> str:
        return pattern.sub(lambda m: names.get(m[1]) or names[m[1].title()].upper(), text)

    def leaks(text: str) -> list[str]:
        """Capitalized words close to a real name: OCR misspellings and diminutives of a name slip
        past the exact map. Loose on purpose: a false alarm costs one "_allow" entry, a miss publishes a name."""
        words = set(re.findall(r"\b[А-ЯІЇЄҐ][а-яіїєґ'’ʼ]{2,}\b", text)) - pseudonyms - allow
        return sorted(w for w in words if difflib.get_close_matches(w, keys, n=1, cutoff=0.75)
                      or any(len(k) >= 4 and w[:4] == k[:4] for k in keys))

    return anonymize, leaks


# ---------------------------------------------------------------- normalize, dedup

ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = ZERO_WIDTH.sub("", text).replace("ʼ", "'").replace("’", "'")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)            # word hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


# ---------------------------------------------------------------- chunk

def chunk_day(doc: dict) -> list[dict]:
    """One table row = one chunk: a lesson is the unit people ask about ("що було з математикою 12.11?").
    The date and lesson go in front of the text, so the chunk is self-contained for BM25 and embeddings."""
    chunks = []
    for line in doc["text"].split("\n"):
        if not line.startswith("| ") or line.startswith("| Урок") or line.startswith("|---"):
            continue
        activity, situation, success, difficulty = ([c.strip() for c in line.strip()[1:-1].split("|")] + [""] * 4)[:4]
        y, m, d = doc["date"].split("-")
        header = f"{d}.{m}.{y}, {int(d)} {MONTHS_GEN[int(m) - 1]} ({doc['weekday']}), {activity}."
        parts = [header, situation and f"Що робили: {situation}",
                 success and f"Успіхи: {success}", difficulty and f"Труднощі: {difficulty}"]
        chunks.append({"section": activity, "subject": subject_of(activity), "text": "\n".join(p for p in parts if p)})
    return chunks


def chunk_week(doc: dict) -> list[dict]:
    """One section of a weekly report = one chunk; a section longer than MAX_SECTION_TOKENS splits by paragraph."""
    chunks, title = [], doc["title"]
    for block in re.split(r"\n(?=## )", doc["text"]):
        lines = block.strip().split("\n")
        if lines[0].startswith("# "):
            continue
        section = lines[0].lstrip("# ").strip()
        body, piece = [l for l in lines[1:] if l.strip()], []
        for line in body:
            if piece and n_tokens("\n".join(piece + [line])) > MAX_SECTION_TOKENS:
                chunks.append({"section": section, "subject": "", "text": f"{title}. {section}\n" + "\n".join(piece)})
                piece = []
            piece.append(line)
        if piece:
            chunks.append({"section": section, "subject": "", "text": f"{title}. {section}\n" + "\n".join(piece)})
    return chunks


def chunk_fixed(text: str) -> list[str]:
    tokens = ENC.encode(text)
    return [ENC.decode(tokens[i:i + FIXED_TOKENS]) for i in range(0, max(1, len(tokens) - FIXED_OVERLAP),
                                                                    FIXED_TOKENS - FIXED_OVERLAP)]


def chunk_stats(texts: list[str]) -> dict:
    """Costs of a chunking: cut table rows, chunks that mix several lessons, size spread."""
    rows = lambda t: [l for l in t.split("\n") if l.startswith("|") and not l.startswith(("| Урок", "|---"))]
    cut = sum(1 for t in texts if any(not (l.startswith("| ") and l.endswith(" |")) for l in t.split("\n") if "|" in l))
    mixed = sum(1 for t in texts if len(rows(t)) > 1)
    sizes = [n_tokens(t) for t in texts] or [0]
    return {"chunks": len(texts), "cut_rows": cut, "mixed_lessons": mixed,
            "avg_tokens": round(sum(sizes) / len(sizes)), "max_tokens": max(sizes)}


# ---------------------------------------------------------------- run

def load_docs() -> tuple[list[dict], list[dict]]:
    """Every raw file -> doc dict; photo pages of one date merge into one day doc. Returns (docs, skipped)."""
    docs, skipped = [], []
    for path in sorted((RAW / "days").glob("*.md")):
        text = read_text(path)
        weekday = re.search(r", (\S+)$", text.split("\n")[0])
        docs.append({"doc_id": f"daily/{path.stem}", "doc_type": "daily", "format": "md", "date": path.stem,
                     "weekday": weekday[1] if weekday else "", "sources": [f"days/{path.name}"],
                     "raw_hash": sha(path.read_bytes()), "text": text})
    for path in sorted((RAW / "weekly").glob("*.docx")):
        text = extract_docx(path)
        title = text.split("\n")[0].lstrip("# ")
        m = re.search(r"\((\d{1,2})\D+(\d{1,2})\.(\d{2})\)", title)
        end = f"{path.stem[:4]}-{m[3]}-{int(m[2]):02d}" if m else ""
        docs.append({"doc_id": f"weekly/{path.stem}", "doc_type": "weekly", "format": "docx", "date": end,
                     "week": path.stem, "weekday": "", "title": title, "sources": [f"weekly/{path.name}"],
                     "raw_hash": sha(path.read_bytes()), "text": text})

    # Synthetic test documents (HW3): two editions of one rule + a note with a prompt injection. Committed, not private.
    for path in sorted((ROOT / "data" / "synthetic").glob("*.md")):
        kind, day = path.stem.split("-", 1)
        docs.append({"doc_id": f"{kind}/{day}", "doc_type": kind, "format": "md", "date": day, "weekday": "",
                     "sources": [f"synthetic/{path.name}"], "raw_hash": sha(path.read_bytes()), "synthetic": True,
                     "text": read_text(path)})

    pages, seen_images = defaultdict(list), {}
    photos = sorted(p for p in (RAW / "photos").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for i, path in enumerate(photos, 1):
        h = sha(path.read_bytes())
        if h in seen_images:
            skipped.append({"source": f"photos/{path.name}", "status": "exact_duplicate", "of": seen_images[h]})
            continue
        seen_images[h] = f"photos/{path.name}"
        print(f"  ocr {i}/{len(photos)} {path.name}", file=sys.stderr)
        page = ocr(path)
        if not page.get("is_diary_page", True):
            skipped.append({"source": f"photos/{path.name}", "status": "not_a_diary_page"})
            continue
        pages[photo_date(page, path)].append((path, h, page))
    photo_dates = set(pages)
    for day, items in sorted(pages.items()):
        rows = [r for _, _, page in items for r in page["rows"]]
        d = datetime.fromisoformat(day)
        docs.append({"doc_id": f"daily/{day}", "doc_type": "daily", "format": "photo", "date": day,
                     "weekday": WEEKDAYS[d.weekday()], "sources": [f"photos/{p.name}" for p, _, _ in items],
                     "raw_hash": sha("".join(h for _, h, _ in items)),
                     "text": day_markdown(d.strftime("%d.%m.%Y"), WEEKDAYS[d.weekday()], rows)})
    # A photographed day replaces its text transcript: same day, the photo is the primary source.
    for doc in [d for d in docs if d["doc_type"] == "daily" and d["format"] == "md" and d["date"] in photo_dates]:
        docs.remove(doc)
        skipped.append({"source": doc["sources"][0], "status": "superseded_by_photo", "of": f"daily/{doc['date']}"})
    return docs, skipped


def run() -> dict:
    anonymize, leaks = anonymizer()
    docs, skipped = load_docs()
    found = {}
    for doc in docs:
        doc["text"] = normalize(anonymize(doc["text"]))
        doc.setdefault("title", doc["text"].split("\n")[0].lstrip("# "))
        doc["title"] = anonymize(doc["title"])
        if bad := leaks(doc["text"]):
            found[doc["doc_id"]] = bad
    if found:
        # Printed locally only (data/raw is private); add each word to names.json or to its "_allow" list.
        sys.exit(f"possible real names left after anonymization: {found}")

    by_hash = {}
    for doc in list(docs):
        doc["doc_hash"] = sha(doc["text"])
        if doc["doc_hash"] in by_hash:
            docs.remove(doc)
            skipped.append({"source": doc["doc_id"], "status": "exact_duplicate", "of": by_hash[doc["doc_hash"]]})
        else:
            by_hash[doc["doc_hash"]] = doc["doc_id"]

    chunks, fixed_texts = [], []
    for doc in sorted(docs, key=lambda d: d["doc_id"]):
        pieces = chunk_day(doc) if doc["doc_type"] == "daily" else chunk_week(doc)
        fixed_texts += chunk_fixed(doc["text"])
        for i, c in enumerate(pieces):
            chunks.append({"chunk_id": f"{doc['doc_id']}#{i}", "doc_id": doc["doc_id"], "doc_type": doc["doc_type"],
                           "format": doc["format"], "source": ", ".join(doc["sources"]), "title": doc["title"],
                           "section": c["section"], "subject": c["subject"], "date": doc["date"],
                           "weekday": doc["weekday"], "week": doc.get("week", ""), "doc_hash": doc["doc_hash"][:16],
                           "chunk_index": i, "n_tokens": n_tokens(c["text"]), "text": c["text"],
                           "pipeline_version": PIPELINE_VERSION})
        path = OUT / "corpus" / f"{doc['doc_id']}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc["text"], encoding="utf-8")

    with (OUT / "chunks.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    stats = {"structure": chunk_stats([c["text"] for c in chunks if c["doc_type"] == "daily"]
                                      + [c["text"] for c in chunks if c["doc_type"] == "weekly"]),
             f"fixed_{FIXED_TOKENS}_{FIXED_OVERLAP}": chunk_stats(fixed_texts)}
    manifest = {
        "dataset_version": sha(PIPELINE_VERSION + "".join(sorted(d["raw_hash"] for d in docs)))[:16],
        "pipeline_version": PIPELINE_VERSION, "ocr": f"{OCR_MODEL} / {OCR_PROMPT}",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "docs": {d["doc_id"]: {"type": d["doc_type"], "format": d["format"], "date": d["date"], "sources": d["sources"],
                               "raw_hash": d["raw_hash"][:16], "doc_hash": d["doc_hash"][:16],
                               "chunks": sum(1 for c in chunks if c["doc_id"] == d["doc_id"]),
                               **({"synthetic": True} if d.get("synthetic") else {})} for d in docs},
        "skipped": skipped, "chunking": stats}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = run()
    formats = defaultdict(int)
    for d in m["docs"].values():
        formats[d["format"]] += 1
    print(f"docs {len(m['docs'])} {dict(formats)} | skipped {len(m['skipped'])} | dataset {m['dataset_version']}")
    print(f"{'chunking':<16} chunks  cut_rows  mixed_lessons  avg_tok  max_tok")
    for name, s in m["chunking"].items():
        print(f"{name:<16} {s['chunks']:>6} {s['cut_rows']:>9} {s['mixed_lessons']:>14} {s['avg_tokens']:>8} {s['max_tokens']:>8}")
