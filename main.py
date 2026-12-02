"""One command for the whole pipeline:  python main.py

With data/raw/ present (the author's machine: real photos and transcripts) it first rebuilds the corpus:
prepare -> OCR (cached) -> anonymize -> chunks. Without it (a fresh clone) it starts from the committed,
anonymized data/chunks.jsonl. Then: offline checks, retrieval eval, answer evals with the judge, gates.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

steps = []
if (ROOT / "data" / "raw" / "transcripts.csv").exists():
    steps += [["prepare.py"], ["ingest.py"]]
steps += [["test_ingest.py"], ["test_agent.py"], ["agent_evals.py", "--lint"], ["evals.py", "--lint"], ["search.py", "--gate"], ["evals.py", "--judge", "--gate"]]

for step in steps:
    print(f"\n==> python {' '.join(step)}", flush=True)
    if subprocess.run([sys.executable, *step], cwd=ROOT).returncode:
        sys.exit(f"step failed: {' '.join(step)}")
print("\nall steps passed; report: evals/results/report.md")
