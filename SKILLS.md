# SKILLS.md — IPD446 Migration Skills

## Skill: `convert_pluto_to_jupyter`

**Trigger:** Cualquier archivo `.jl` de Pluto que deba convertirse a `.ipynb`.

---

### Descripción

Convierte un notebook de Pluto.jl (Julia) a un Jupyter Notebook Python (`.ipynb`) preservando la estructura pedagógica: secciones Markdown, código, experimentos y visualizaciones.

---

### Protocolo de lectura del `.jl`

Los archivos Pluto tienen esta estructura interna:

```julia
### A Pluto.jl notebook ###
# v0.x.x

using Markdown
using InteractiveUtils

# ╔═╡ [UUID]
md"""
## Título de sección
Texto markdown...
"""

# ╔═╡ [UUID]
begin
    # código Julia
end

# ╔═╡ Cell order:
# ╠═[UUID]
# ╟─[UUID]
```

**Reglas de parsing:**
- `╟─` → celda Markdown (texto/documentación)
- `╠═` → celda de código
- `md"""..."""` → contenido Markdown literal
- `begin...end` → bloque de código a convertir
- `@bind var Slider(...)` → reemplazar con variable fija y comentario `# [PLUTO-INTERACTIVE: rango X:Y]`
- `PlutoUI.*` → eliminar (no existe en Jupyter)

---

### Algoritmo de conversión paso a paso

```python
# PASO 1: Leer el .jl
with open("Chapter_XX_Title.jl", "r", encoding="utf-8") as f:
    content = f.read()

# PASO 2: Separar celdas por UUID (╔═╡)
import re
cells = re.split(r'# ╔═╡ [a-f0-9\-]+\n', content)

# PASO 3: Clasificar cada celda
def classify_cell(cell_text):
    stripped = cell_text.strip()
    if stripped.startswith('md"""') or stripped.startswith('# md"""'):
        return "markdown"
    elif stripped.startswith("# ╟─"):
        return "markdown"
    else:
        return "code"

# PASO 4: Construir estructura nbformat
import nbformat

nb = nbformat.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {"name": "python", "version": "3.10.0"}
}

# PASO 5: Primera celda siempre: imports + header
header_cell = nbformat.v4.new_code_cell("""\
# Capítulo X: [Título]
# Migrado desde Julia/Pluto — IPD446 UTFSM
# Original: Chapter_XX_Title.jl

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.figsize'] = (10, 6)
np.random.seed(42)
""")
nb.cells.append(header_cell)

# PASO 6: Agregar celdas convertidas
for cell_text in cells:
    cell_type = classify_cell(cell_text)
    converted = translate_julia_to_python(cell_text)  # ver función abajo
    
    if cell_type == "markdown":
        nb.cells.append(nbformat.v4.new_markdown_cell(converted))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(converted))

# PASO 7: Guardar
output_path = "Chapter_XX_Title.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
```

---

### Función `translate_julia_to_python`

```python
def translate_julia_to_python(julia_code: str) -> str:
    """Traduce código Julia a Python. Aplica sustituciones en orden."""
    import re
    
    code = julia_code
    
    # --- Eliminar sintaxis Pluto ---
    code = re.sub(r'### A Pluto\.jl notebook ###.*?\n', '', code)
    code = re.sub(r'# [╔╟╠╚].*?\n', '', code)
    code = re.sub(r'@bind\s+(\w+)\s+\w+\(([^)]+)\)', 
                  lambda m: f'{m.group(1)} = {_default_value(m.group(2))}  # [PLUTO-INTERACTIVE: {m.group(2)}]',
                  code)
    code = re.sub(r'using PlutoUI.*?\n', '', code)
    code = re.sub(r'using Plots.*?\n', '', code)
    
    # --- Imports Julia → Python ---
    code = re.sub(r'using Statistics\b', '# numpy provee mean, std, var', code)
    code = re.sub(r'using Random\b', '# np.random ya disponible', code)
    code = re.sub(r'using LinearAlgebra\b', 'import numpy.linalg as la', code)
    
    # --- Tipos y estructuras ---
    code = re.sub(r'\bmutable struct\b', 'class', code)  # simplificado
    code = re.sub(r'\bstruct\b', 'class', code)
    code = re.sub(r'\bFloat64\b', 'float', code)
    code = re.sub(r'\bInt64\b|\bInt\b', 'int', code)
    code = re.sub(r'\bBool\b', 'bool', code)
    code = re.sub(r'::(\w+)', '', code)  # eliminar type annotations
    
    # --- Arrays y operaciones ---
    code = re.sub(r'\bzeros\((\w+),\s*(\w+)\)', r'np.zeros((\1, \2))', code)
    code = re.sub(r'\bzeros\((\w+)\)', r'np.zeros(\1)', code)
    code = re.sub(r'\bones\((\w+),\s*(\w+)\)', r'np.ones((\1, \2))', code)
    code = re.sub(r'\bfill\(([^,]+),\s*(\w+)\)', r'np.full(\2, \1)', code)
    code = re.sub(r'\brand\(\)', 'np.random.rand()', code)
    code = re.sub(r'\brandn\(\)', 'np.random.randn()', code)
    code = re.sub(r'\bargmax\((\w+)\)', r'np.argmax(\1)', code)
    code = re.sub(r'\bargmin\((\w+)\)', r'np.argmin(\1)', code)
    code = re.sub(r'\bmaximum\((\w+)\)', r'np.max(\1)', code)
    code = re.sub(r'\bminimum\((\w+)\)', r'np.min(\1)', code)
    code = re.sub(r'\bmean\((\w+)\)', r'np.mean(\1)', code)
    code = re.sub(r'\bstd\((\w+)\)', r'np.std(\1)', code)
    code = re.sub(r'\bsum\((\w+)\)', r'np.sum(\1)', code)
    code = re.sub(r'\blength\((\w+)\)', r'len(\1)', code)
    code = re.sub(r'\bpush!\((\w+),\s*(.+)\)', r'\1.append(\2)', code)
    
    # --- Rango: 1:n → range(n) con advertencia ---
    code = re.sub(r'\b1:(\w+)\b', r'range(\1)  # ⚠️ Python 0-indexed', code)
    code = re.sub(r'\b(\w+):(\w+):(\w+)\b', 
                  r'np.arange(\1, \3+1, \2)', code)  # start:step:end
    
    # --- Control de flujo ---
    code = re.sub(r'\bfor (\w+) in (.+)\n', r'for \1 in \2:\n', code)
    code = re.sub(r'\bif (.+)\n', r'if \1:\n', code)
    code = re.sub(r'\belseif\b', 'elif', code)
    code = re.sub(r'\bend\b', '', code)  # Julia end blocks
    code = re.sub(r'\bfunction (\w+)\(([^)]*)\)\n', r'def \1(\2):\n', code)
    code = re.sub(r'\breturn\b', 'return', code)
    
    # --- Plots ---
    code = re.sub(r'\bplot\(([^)]+)\)', r'plt.plot(\1)', code)
    code = re.sub(r'\bscatter!\(([^)]+)\)', r'plt.scatter(\1)', code)
    code = re.sub(r'\bplot!\(([^)]+)\)', r'plt.plot(\1)', code)
    code = re.sub(r'\bhistogram\(([^)]+)\)', r'plt.hist(\1)', code)
    code = re.sub(r'\bxlabel!\("([^"]+)"\)', r'plt.xlabel("\1")', code)
    code = re.sub(r'\bylabel!\("([^"]+)"\)', r'plt.ylabel("\1")', code)
    code = re.sub(r'\btitle!\("([^"]+)"\)', r'plt.title("\1")', code)
    
    # --- I/O ---
    code = re.sub(r'\bprintln\((.+)\)', r'print(\1)', code)
    code = re.sub(r'\b@printf\b', '# @printf → usar f-string: print(f"...")', code)
    
    # --- Operadores ---
    code = code.replace('^', '**')  # potencia
    code = re.sub(r'#=.*?=#', '', code, flags=re.DOTALL)  # comentarios bloque
    
    # --- Limpiar begin/end de Pluto ---
    code = re.sub(r'^\s*begin\s*\n', '', code)
    code = re.sub(r'^\s*end\s*$', '', code, flags=re.MULTILINE)
    
    return code.strip()


def _default_value(param_str: str) -> str:
    """Extrae valor por defecto de un slider/widget Pluto."""
    # Slider(0.0:0.1:1.0, default=0.5) → 0.5
    match = re.search(r'default\s*=\s*([^\),]+)', param_str)
    if match:
        return match.group(1).strip()
    # Slider(1:10) → primer valor
    match = re.search(r'(\d+\.?\d*)', param_str)
    return match.group(1) if match else '1'
```

---

### Script bash de automatización completa

Guardar como `migrate.sh` en la raíz del proyecto y ejecutar con `bash migrate.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(pwd)"
JULIA_BACKUP="_julia_original"
LOG_FILE="MIGRATION_LOG.md"

# Crear estructura de backup
mkdir -p "$JULIA_BACKUP/modules" "$JULIA_BACKUP/infra" "utils"

# Iniciar log
echo "# Migration Log — IPD446 Julia → Python" > "$LOG_FILE"
echo "Fecha: $(date)" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"

# Instalar dependencias Python si no existen
pip install nbformat jupyter nbconvert --quiet 2>/dev/null || true

# Función de conversión por capítulo
convert_chapter() {
    local chapter_dir="$1"
    local jl_file="$2"
    local chapter_name="$(basename "$chapter_dir")"
    
    echo "→ Convirtiendo $jl_file ..."
    
    # Crear backup dir
    mkdir -p "$JULIA_BACKUP/$chapter_name"
    
    # Convertir usando el script Python
    python3 _convert_notebook.py "$jl_file" || {
        echo "| ❌ | $jl_file | Error de conversión |" >> "$LOG_FILE"
        return 1
    }
    
    # Determinar nombre del ipynb generado
    local ipynb="${jl_file%.jl}.ipynb"
    
    # Verificar ejecución (sin outputs, solo sintaxis)
    jupyter nbconvert --to notebook --execute "$ipynb" \
        --output "$ipynb" --ExecutePreprocessor.timeout=120 2>/dev/null && {
        echo "| ✅ | $jl_file | OK |" >> "$LOG_FILE"
    } || {
        echo "| ⚠️ | $jl_file | Conversión OK, errores en ejecución (revisar) |" >> "$LOG_FILE"
    }
    
    # Mover .jl original al backup
    mv "$jl_file" "$JULIA_BACKUP/$chapter_name/"
    echo "  Movido $jl_file → $JULIA_BACKUP/$chapter_name/"
}

# Header del log
echo "| Estado | Archivo | Nota |" >> "$LOG_FILE"
echo "|--------|---------|------|" >> "$LOG_FILE"

# Convertir cada capítulo
for chapter_dir in Chapter-*/; do
    for jl_file in "$chapter_dir"*.jl; do
        [ -f "$jl_file" ] && convert_chapter "$chapter_dir" "$jl_file"
    done
done

# Mover módulos de utilidades
for mod in ApproximationUtils.jl NonTabularRL.jl TabularRL.jl; do
    [ -f "$mod" ] && mv "$mod" "$JULIA_BACKUP/modules/"
done

# Mover infraestructura Julia
for infra in setup.jl update_packages.jl PlutoStartup.jl start.sh update.sh setup.sh; do
    [ -f "$infra" ] && mv "$infra" "$JULIA_BACKUP/infra/"
done
[ -d "PlutoStartup" ] && mv PlutoStartup "$JULIA_BACKUP/infra/"

echo ""
echo "✅ Migración completa. Ver $LOG_FILE para detalles."
```

---

### Skill: `create_python_utils`

**Trigger:** Cuando se necesita convertir un módulo `.jl` de utilidades a Python.

**Protocolo:**
1. Leer el `.jl` completo
2. Identificar: structs → dataclasses, funciones → funciones/métodos, constantes
3. Crear `utils/nombre_modulo.py` con docstring del módulo
4. Estructura esperada:

```python
"""
tabular_rl.py — Módulo de RL Tabular
Migrado desde TabularRL.jl — IPD446 UTFSM
"""

from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np


@dataclass
class Environment:
    """[descripción del entorno original]"""
    n_states: int
    n_actions: int
    # ... campos del struct original
    
    def step(self, state: int, action: int):
        """Transición de estado."""
        raise NotImplementedError


# Funciones auxiliares del módulo original...
```

---

### Skill: `update_readme`

**Trigger:** Al finalizar la migración completa.

**Acción:** Actualizar `README.md` agregando una sección `## Python Setup`:

```markdown
## Python Setup

Este repositorio ha sido migrado de Julia/Pluto a Python/Jupyter.

### Requisitos
- Python ≥ 3.10
- `pip install numpy matplotlib seaborn pandas scipy jupyter nbformat`

### Ejecutar notebooks
```bash
jupyter notebook
# Abrir Chapter-XX/Chapter_XX_*.ipynb
```

### Archivos Julia originales
Los notebooks `.jl` originales se encuentran en `_julia_original/` para referencia.
```

---

### Notas importantes

- Los índices en Julia son **1-based**, en Python **0-based**. Siempre revisar loops y slices.
- `end` en Julia indexing (`arr[2:end]`) → `arr[1:]` en Python.
- Las funciones con `!` en Julia modifican in-place; en Python esto suele ser el comportamiento por defecto de los métodos.
- Los tipos `Nothing` / `nothing` en Julia → `None` en Python.
- Dejar un comentario `# [JULIA]: código original` cuando la traducción no sea obvia.
