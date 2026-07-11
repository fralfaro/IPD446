#!/usr/bin/env python3
"""Driver de migración Etapa 1: convierte los 13 capítulos a .ipynb."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pluto_to_jupyter import build_notebook
import nbformat

ROOT = Path(__file__).resolve().parent.parent

CHAPTERS = {
    "01": ("Chapter-01/Chapter_01_Introduction_notebook.jl", "Introduction"),
    "02": ("Chapter-02/Chapter_02_Multi-armed_Bandits_notebook.jl", "Multi-armed Bandits"),
    "03": ("Chapter-03/Chapter_03_Finite_Markov_Decision_Processes_notebook.jl", "Finite Markov Decision Processes"),
    "04": ("Chapter-04/Chapter_04_Dynamic_Programming_notebook.jl", "Dynamic Programming"),
    "05": ("Chapter-05/Chapter_05_Monte_Carlo_Methods.jl", "Monte Carlo Methods"),
    "06": ("Chapter-06/Chapter_06_Temporal_Difference_Learning.jl", "Temporal-Difference Learning"),
    "07": ("Chapter-07/Chapter_07_n_Step_Bootstrapping.jl", "n-Step Bootstrapping"),
    "08": ("Chapter-08/Chapter_08_Planning_&_Learning_with_Tabular_Methods.jl", "Planning & Learning with Tabular Methods"),
    "09": ("Chapter-09/Chapter_09_On-policy_Prediction_with_Approximation.jl", "On-policy Prediction with Approximation"),
    "10": ("Chapter-10/Chapter_10_On_policy_Control_with_Approximation.jl", "On-policy Control with Approximation"),
    "11": ("Chapter-11/Chapter_11_Off_policy_Methods_with_Approximation.jl", "Off-policy Methods with Approximation"),
    "12": ("Chapter-12/Chapter_12_Eligibility_Traces.jl", "Eligibility Traces"),
    "13": ("Chapter-13/Chapter_13_Policy_Gradient_Methods.jl", "Policy Gradient Methods"),
}

results = {}
for num, (relpath, title) in CHAPTERS.items():
    jl = ROOT / relpath
    if not jl.exists():
        results[num] = {"error": "missing", "path": relpath}
        continue
    out = jl.with_suffix(".ipynb")
    nb, stats = build_notebook(jl, title, str(int(num)))
    nbformat.write(nb, str(out))
    results[num] = {
        "title": title,
        "out": str(out.relative_to(ROOT)),
        "src": relpath,
        "stats": stats,
        "total_cells": len(nb.cells),
    }
    print(f"Ch{num}: {len(nb.cells)} celdas | {stats}")

(ROOT / "tools" / "_migration_stats.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
print("\nEscrito tools/_migration_stats.json")
