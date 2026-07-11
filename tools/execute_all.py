#!/usr/bin/env python3
"""Ejecuta cada .ipynb migrado y registra pass/fail + primer error."""
import json
import sys
from pathlib import Path

import nbformat
from nbclient.exceptions import CellExecutionError
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
stats = json.loads((ROOT / "tools" / "_migration_stats.json").read_text())

results = {}
for num, info in stats.items():
    if "out" not in info:
        results[num] = {"exec": "skip", "reason": info.get("error")}
        continue
    nb_path = ROOT / info["out"]
    nb = nbformat.read(str(nb_path), as_version=4)
    ep = ExecutePreprocessor(timeout=300, kernel_name="ipd446", allow_errors=False)
    try:
        ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
        nbformat.write(nb, str(nb_path))  # guardar con outputs
        results[num] = {"exec": "ok"}
        print(f"Ch{num}: OK")
    except CellExecutionError as e:
        msg = str(e).splitlines()
        err = next((l for l in reversed(msg) if l.strip()), "")[:200]
        results[num] = {"exec": "fail", "error": err}
        print(f"Ch{num}: FAIL -> {err}")
    except Exception as e:  # noqa
        results[num] = {"exec": "fail", "error": f"{type(e).__name__}: {str(e)[:180]}"}
        print(f"Ch{num}: FAIL ({type(e).__name__}) -> {str(e)[:120]}")

(ROOT / "tools" / "_exec_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
print("\nEscrito tools/_exec_results.json")
