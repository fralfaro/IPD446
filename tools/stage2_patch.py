#!/usr/bin/env python3
"""
stage2_patch.py — Utilidades para la Etapa 2.

Reemplaza celdas de código concretas (localizadas por una firma de texto del
Julia preservado) por Python genuinamente ejecutable, manteniendo intacto todo
el Markdown. Pensado para editar los .ipynb de la Etapa 1 de forma quirúrgica y
reproducible.
"""
from __future__ import annotations
from pathlib import Path
import nbformat


def load(nb_path):
    return nbformat.read(str(nb_path), as_version=4)


def save(nb, nb_path):
    nbformat.write(nb, str(nb_path))


def find_cell(nb, signature: str, kind="code"):
    """Índice de la primera celda `kind` cuyo source contiene `signature`."""
    for i, c in enumerate(nb.cells):
        if c.cell_type == kind and signature in c.source:
            return i
    return -1


def replace_code(nb, signature: str, new_src: str) -> bool:
    """Reemplaza el source de la celda que contiene `signature`. Devuelve éxito."""
    i = find_cell(nb, signature)
    if i < 0:
        return False
    nb.cells[i] = nbformat.v4.new_code_cell(new_src)
    return True


def drop_cells(nb, signatures) -> int:
    """Elimina celdas de código que contengan cualquiera de las firmas dadas
    (p.ej. Manifest.toml / Project.toml de Pluto, sin sentido en Python)."""
    keep, dropped = [], 0
    for c in nb.cells:
        if c.cell_type == "code" and any(s in c.source for s in signatures):
            dropped += 1
            continue
        keep.append(c)
    nb.cells = keep
    return dropped


def insert_after(nb, signature: str, new_src: str, kind="code") -> bool:
    i = find_cell(nb, signature)
    if i < 0:
        return False
    cell = (nbformat.v4.new_code_cell(new_src) if kind == "code"
            else nbformat.v4.new_markdown_cell(new_src))
    nb.cells.insert(i + 1, cell)
    return True
