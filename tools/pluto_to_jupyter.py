#!/usr/bin/env python3
"""
pluto_to_jupyter.py — Conversor robusto Pluto.jl (Julia) -> Jupyter (Python)
IPD446 UTFSM — Migración Julia -> Python

Filosofía (Etapa 1, pasada mecánica):
  * Markdown se preserva 100% fiel (teoría, ejercicios, LaTeX intacto).
  * El ORDEN real de celdas se toma de la sección `# ╔═╡ Cell order:`
    (Pluto guarda las celdas desordenadas en el cuerpo del archivo).
  * El código se traduce best-effort con sustituciones SEGURAS. Cuando la
    traducción no es trivial (structs, macros @, multiple dispatch, `where`,
    GPU, plotting Pluto), se conserva el Julia ORIGINAL como bloque comentado
    con un marcador claro, de modo que:
        - la celda es Python válido (no-op) y el notebook ejecuta,
        - no se pierde nada del original,
        - queda señalizado para la profundización de la Etapa 2.

Devuelve además estadísticas de conversión (por celda) para MIGRATION_LOG.md.
"""
from __future__ import annotations
import re
import sys
import json
import argparse
from pathlib import Path

import nbformat

UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
CELL_MARKER = re.compile(rf"^# ╔═╡ ({UUID})\s*$", re.M)
ORDER_MARKER = re.compile(r"^# ╔═╡ Cell order:\s*$", re.M)
ORDER_LINE = re.compile(rf"^# (╟─|╠═)({UUID})")

# ---------------------------------------------------------------------------
# 1. Parsing del archivo Pluto
# ---------------------------------------------------------------------------

def parse_pluto(text: str):
    """Devuelve (cells: dict[uuid->src], order: list[(uuid, fold)], version)."""
    version = ""
    m = re.search(r"# (v[0-9][0-9.]*)", text[:200])
    if m:
        version = m.group(1)

    # Separar la sección "Cell order" del cuerpo
    order_match = ORDER_MARKER.search(text)
    body = text[: order_match.start()] if order_match else text
    order_section = text[order_match.end():] if order_match else ""

    # Recolectar celdas del cuerpo
    cells: dict[str, str] = {}
    matches = list(CELL_MARKER.finditer(body))
    for i, mt in enumerate(matches):
        uuid = mt.group(1)
        start = mt.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        cells[uuid] = body[start:end].strip("\n")

    # Parsear el orden real
    order: list[tuple[str, str]] = []
    if order_section:
        for line in order_section.splitlines():
            om = ORDER_LINE.match(line.strip())
            if om:
                fold, uuid = om.group(1), om.group(2)
                order.append((uuid, fold))
    # Fallback: si no hay Cell order, usar el orden de aparición
    if not order:
        order = [(u, "╠═") for u in cells.keys()]

    return cells, order, version


# ---------------------------------------------------------------------------
# 2. Clasificación y extracción de Markdown
# ---------------------------------------------------------------------------

MD_STR = re.compile(r'md"""(.*?)"""', re.S)
MD_STR_SHORT = re.compile(r'md"((?:[^"\\]|\\.)*)"')
HTML_STR = re.compile(r'html"""(.*?)"""', re.S)
HTL_STR = re.compile(r'@htl\(?\s*"""(.*?)"""', re.S)


def strip_begin_end(src: str) -> str:
    s = src.strip()
    if s.startswith("begin\n") and s.endswith("end"):
        inner = s[len("begin\n"):-len("end")]
        return inner.strip("\n")
    return src


def is_markdown_cell(src: str, fold: str) -> bool:
    s = strip_begin_end(src).lstrip()
    if s.startswith('md"') or s.startswith("md\"\"\""):
        return True
    if s.startswith('html"') or s.startswith("@htl"):
        return True
    return False


def extract_markdown(src: str) -> str:
    """Extrae el contenido markdown/HTML de una celda Pluto md/html."""
    s = strip_begin_end(src)
    m = MD_STR.search(s)
    if m:
        return _clean_md(m.group(1))
    m = MD_STR_SHORT.search(s)
    if m:
        return _clean_md(m.group(1))
    m = HTML_STR.search(s) or HTL_STR.search(s)
    if m:
        # HTML embebido: Jupyter lo renderiza dentro de una celda markdown
        return _clean_md(m.group(1))
    # Si no se pudo extraer, devolver el crudo como bloque de código julia
    return "```julia\n" + s.strip() + "\n```"


def _clean_md(text: str) -> str:
    # Desescapar comillas y dólar escapados de Julia
    text = text.replace('\\"""', '"""')
    text = text.replace(r"\$", "$")
    # Interpolaciones dinámicas de Pluto $(...) -> marcarlas discretamente
    # (no se pueden evaluar en un notebook estático).
    text = re.sub(r"\$\(([^)]*)\)", r"`⟨\1⟩`", text)
    return text.strip("\n")


# ---------------------------------------------------------------------------
# 3. Traducción de código Julia -> Python (conservadora)
# ---------------------------------------------------------------------------

# Señales de que una celda NO es traducible de forma segura por regex.
COMPLEX_SIGNALS = [
    r"\bstruct\b", r"\bmutable struct\b", r"\bmacro\b", r"\bwhere\b",
    r"\babstract type\b", r"\bprimitive type\b", r"@\w+",  # macros
    r"::\s*\w+\{", r"\bfunction\b.*\{", r"CUDA", r"cuda", r"NVIDIA",
    r"FCANN", r"PlutoPlotly", r"PlutoUI", r"@bind", r"Threads",
    r"\bquote\b", r"->.*->.*->",  # cadenas de lambdas
]
COMPLEX_RE = re.compile("|".join(COMPLEX_SIGNALS))

# Celdas de "plumbing" de Pluto que se convierten en no-op.
PLUTO_NOOP = re.compile(
    r"^\s*(using|import)\b|TableOfContents|PlutoUI|@bind|html\"|@htl", re.M
)

SAFE_SUBS = [
    (re.compile(r"\bprintln\("), "print("),
    (re.compile(r"\bprint\("), "print("),
    (re.compile(r"\btrue\b"), "True"),
    (re.compile(r"\bfalse\b"), "False"),
    (re.compile(r"\bnothing\b"), "None"),
    (re.compile(r"\belseif\b"), "elif"),
    (re.compile(r"\bnthreads\(\)"), "1"),
]


def looks_simple(code: str) -> bool:
    return not COMPLEX_RE.search(code)


def julia_block_comment(src: str, reason: str) -> str:
    """Conserva el Julia original como comentario Python válido (no-op)."""
    header = (
        f"# ─────────────────────────────────────────────────────────────\n"
        f"# [JULIA ORIGINAL — pendiente de traducción manual (Etapa 2)]\n"
        f"# Motivo: {reason}\n"
        f"# ─────────────────────────────────────────────────────────────\n"
    )
    commented = "\n".join(
        ("# " + line) if line.strip() else "#" for line in src.splitlines()
    )
    return header + commented


def translate_code(src: str) -> tuple[str, str]:
    """Devuelve (python_src, status) donde status in {auto, noop, manual}."""
    raw = strip_begin_end(src).strip()
    if not raw:
        return "", "auto"

    # 1) Plumbing de Pluto -> no-op comentado
    if PLUTO_NOOP.search(raw) and looks_simple(raw) is False:
        return julia_block_comment(raw, "infra Pluto (using/@bind/PlutoUI/HTML)"), "noop"
    if raw.startswith("using") or raw.startswith("import") or "TableOfContents" in raw:
        return (
            "# [Pluto infra: imports/TOC — sin equivalente directo en Jupyter]\n"
            + "\n".join("# " + l for l in raw.splitlines()),
            "noop",
        )

    # 2) Código complejo -> conservar Julia comentado
    if not looks_simple(raw):
        return julia_block_comment(raw, "struct/macro/dispatch/GPU/plotting no trivial"), "manual"

    # 3) Código simple. En la pasada mecánica (Etapa 1) NO ejecutamos la
    #    traducción tentativa: las celdas suelen depender de definiciones que
    #    viven en celdas complejas (comentadas), por lo que ejecutarlas daría
    #    NameError. Preservamos el Julia original comentado (no-op ejecutable) y
    #    lo marcamos como auto-traducible para priorizarlo en la Etapa 2.
    import warnings
    code = raw
    for pat, rep in SAFE_SUBS:
        code = pat.sub(rep, code)
    code = code.replace("^", "**")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        try:
            compile(code, "<cell>", "exec")
            parseable = True
        except (SyntaxError, SyntaxWarning):
            parseable = False
    reason = (
        "código simple auto-traducible (diferido a Etapa 2 por dependencias)"
        if parseable
        else "traducción automática no parseable"
    )
    return julia_block_comment(raw, reason), "auto" if parseable else "manual"


# ---------------------------------------------------------------------------
# 4. Construcción del notebook
# ---------------------------------------------------------------------------

def build_notebook(jl_path: Path, title: str, chapter_no: str):
    text = jl_path.read_text(encoding="utf-8")
    cells, order, version = parse_pluto(text)

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python (IPD446)",
            "language": "python",
            "name": "ipd446",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "migration": {
            "source": jl_path.name,
            "pluto_version": version,
            "tool": "tools/pluto_to_jupyter.py",
        },
    }

    header = (
        f"# Capítulo {chapter_no}: {title}\n"
        f"# Migrado desde Julia/Pluto — IPD446 UTFSM\n"
        f"# Original: {jl_path.name}\n\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import matplotlib\n"
        "import sys, os\n"
        "sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..')))\n"
        "matplotlib.rcParams['figure.figsize'] = (10, 6)\n"
        "try:\n"
        "    plt.style.use('seaborn-v0_8')\n"
        "except OSError:\n"
        "    plt.style.use('ggplot')\n"
        "np.random.seed(42)\n"
    )
    nb.cells.append(nbformat.v4.new_code_cell(header))

    stats = {"markdown": 0, "auto": 0, "noop": 0, "manual": 0, "empty": 0}

    for uuid, fold in order:
        src = cells.get(uuid)
        if src is None:
            continue
        if not src.strip():
            stats["empty"] += 1
            continue
        if is_markdown_cell(src, fold):
            md = extract_markdown(src)
            if md.strip():
                nb.cells.append(nbformat.v4.new_markdown_cell(md))
                stats["markdown"] += 1
        else:
            py, status = translate_code(src)
            if not py.strip():
                stats["empty"] += 1
                continue
            nb.cells.append(nbformat.v4.new_code_cell(py))
            stats[status] += 1

    return nb, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jl_file")
    ap.add_argument("--title", default="")
    ap.add_argument("--chapter", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    jl_path = Path(args.jl_file)
    out = Path(args.out) if args.out else jl_path.with_suffix(".ipynb")
    nb, stats = build_notebook(jl_path, args.title, args.chapter)
    nbformat.write(nb, str(out))
    print(json.dumps({"out": str(out), "stats": stats}))


if __name__ == "__main__":
    main()
