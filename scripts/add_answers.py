"""Add a finished run: python scripts/add_answers.py path/to/doc_Olmo-3-7B-Instruct_8bit.jsonl
Copies the answers into data/answers without the official answers (they belong to the datasets), then run reproduce_results.py."""
import json
import re
import sys
from pathlib import Path

for f in map(Path, sys.argv[1:]):
    m = re.search(r"(doc|coqa)_(.+?)-Instruct_(\w+bit)", f.name)
    if not m: sys.exit(f"Cannot read dataset and model from the file name: {f.name}")
    out = Path(__file__).resolve().parents[1]/"data/answers"/f"{'squad' if m[1] == 'doc' else 'coqa'}_{m[2]}_{m[3]}.jsonl"
    rows = {}
    for line in open(f, encoding="utf-8"):
        try: r = json.loads(line)
        except ValueError: continue
        r.pop("gold", None); rows.setdefault(r["id"], r)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8"); print(out.name, len(rows), "answers")
