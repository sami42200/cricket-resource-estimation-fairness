"""Verify the published snapshot, not the scientific analysis itself."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
    expected, name = line.split("  ", 1)
    actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"FAIL: {name}")
    print(f"PASS: {name}")

original = json.loads((ROOT / "research_notebook.ipynb").read_text())
clean = json.loads((ROOT / "research_notebook_source_only.ipynb").read_text())
assert len(original["cells"]) == len(clean["cells"])
for a, b in zip(original["cells"], clean["cells"]):
    assert a["source"] == b["source"]
for row in json.loads((ROOT / "notebook_cell_manifest.json").read_text()):
    cell = original["cells"][row["cell_index"]]
    assert hashlib.sha256("".join(cell["source"]).encode()).hexdigest() == row["source_sha256"]
    assert len(cell.get("outputs", [])) == row["outputs"]
print("PASS: source and recorded-output inventories match")
print("Integrity checks only; full reproduction requires the original data snapshot and rerunning the notebook.")
