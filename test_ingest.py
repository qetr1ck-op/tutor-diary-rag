"""Offline checks for ingest.py: no network, no real data.  python test_ingest.py"""
import json
import tempfile
from pathlib import Path

import ingest


def test_chunk_day_keeps_columns_with_empty_cells():
    text = ingest.normalize(ingest.day_markdown("14.09.2026", "Понеділок", [
        {"activity": "ЯДС", "situation": "", "success": "Слідкує", "difficulty": "Зміст"}]))
    [chunk] = ingest.chunk_day({"text": text, "date": "2026-09-14", "weekday": "Понеділок"})
    assert "Успіхи: Слідкує" in chunk["text"] and "Труднощі: Зміст" in chunk["text"], chunk
    assert "Що робили" not in chunk["text"] and "|" not in chunk["text"], chunk
    assert chunk["subject"] == "yds"


def test_subject_of_handles_ocr_labels():
    cases = {"1. ЯДС": "yds", "3. Фіз-ра": "pe", "Снід.": "meal", "5. Читання": "reading", "Укр. м": "ukrainian",
             "Укриття": "shelter", "Тривога -> (Укриття)": "shelter", "Матем.": "math", "Хр ет": "ethics",
             "Нотатка": "other"}
    assert {a: ingest.subject_of(a) for a in cases} == cases


def test_photo_date_trusts_page_only_when_plausible():
    p = Path("2026-09-15 18.37.58.jpg")
    assert ingest.photo_date({"date": "15/09"}, p) == "2026-09-15"
    assert ingest.photo_date({"date": "11.09"}, p) == "2026-09-11"   # photo taken days later
    assert ingest.photo_date({"date": "12.11"}, p) == "2026-09-15"   # misread: falls back to file date
    assert ingest.photo_date({"date": None}, p) == "2026-09-15"


def test_anonymizer_maps_case_forms_and_flags_ocr_misspellings():
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "names.json").write_text(json.dumps({"Тарасик": "Петрик", "Тарасика": "Петрика"}), encoding="utf-8")
        ingest.RAW, raw = Path(tmp), ingest.RAW
        try:
            anonymize, leaks = ingest.anonymizer()
        finally:
            ingest.RAW = raw
    assert anonymize("Тарасика хвалили. ТАРАСИК молодець") == "Петрика хвалили. ПЕТРИК молодець"
    assert anonymize("тарасик") == "тарасик"   # lowercase common word is not a name
    assert leaks("Тарасіка похвалили") == ["Тарасіка"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
