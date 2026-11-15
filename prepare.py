"""Export the hand-transcribed diary (data/raw/transcripts.csv) into raw documents:
one .md per day and one .docx per weekly report. Output stays in data/raw (gitignored, real names);
ingest.py anonymizes, and drops a text day when a photo of the same day exists.

    python prepare.py
"""
import csv
import re
from collections import defaultdict

from docx import Document

from ingest import RAW, day_markdown

DATE = re.compile(r"\d{2}\.\d{2}\.\d{4}")


def iso(d: str) -> str:
    day, month, year = d.split(".")
    return f"{year}-{month}-{day}"


def write_week(path, row: list[str]) -> None:
    title, summary, subjects, troubles = (row + [""] * 6)[1], row[3], row[4], (row + [""] * 6)[5]
    doc = Document()
    doc.add_heading(f"Тижневий звіт. {title}", 0)
    doc.add_heading("Загалом", 1)
    doc.add_paragraph(summary)
    doc.add_heading("Предмети", 1)
    doc.add_paragraph(subjects)
    if troubles:
        head, *items = re.split(r"(?<!\()\b\d\)\s*", troubles)  # "1) ..." is a marker, "(4)" a count
        doc.add_heading("Повторювані труднощі", 1)
        if head.strip(" :"):
            doc.add_paragraph(head.strip())
        for item in items:
            doc.add_paragraph(item.strip(" ;."), style="List Number")
    doc.save(path)


def main() -> None:
    rows = list(csv.reader((RAW / "transcripts.csv").open(encoding="utf-8")))
    days, weeks = defaultdict(list), []
    for r in rows:
        if r and r[0] == "Тижневий звіт":
            weeks.append(r)
        elif r and DATE.fullmatch(r[0]):
            days[r[0]].append(r)

    (RAW / "days").mkdir(exist_ok=True)
    (RAW / "weekly").mkdir(exist_ok=True)
    for date, day_rows in days.items():
        cells = [dict(zip(("activity", "situation", "success", "difficulty"), (r + [""] * 6)[2:6])) for r in day_rows]
        (RAW / "days" / f"{iso(date)}.md").write_text(day_markdown(date, day_rows[0][1], cells), encoding="utf-8")
    year = iso(next(iter(days)))[:4]
    for w in weeks:
        week_no = re.search(r"\d+", w[1]).group()
        write_week(RAW / "weekly" / f"{year}-W{week_no}.docx", w)
    print(f"days: {len(days)} .md | weekly: {len(weeks)} .docx")


if __name__ == "__main__":
    main()
