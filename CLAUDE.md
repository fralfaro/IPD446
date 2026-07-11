# CLAUDE.md — IPD446 Julia → Python Migration

## Objetivo del proyecto

Migrar todos los notebooks de Pluto (Julia, `.jl`) del curso IPD446 (Reinforcement Learning) a Jupyter Notebooks Python (`.ipynb`), preservando la estructura pedagógica. Los archivos `.jl` originales deben moverse a una carpeta `_julia_original/` y **nunca eliminarse permanentemente**.

---

## Contexto del proyecto

Repositorio de RL basado en el libro *Reinforcement Learning: An Introduction* (Sutton & Barto). Cada capítulo tiene un notebook Pluto en Julia que debe convertirse a Python con las mismas secciones, experimentos y visualizaciones.

Estructura actual:
```
IPD446/
├── Chapter-01/   Chapter-02/   ...   Chapter-13/
│   └── Chapter_XX_*.jl              (notebooks Pluto)
├── ApproximationUtils.jl            (módulo de utilidades)
├── NonTabularRL.jl                  (módulo RL no tabular)
├── TabularRL.jl                     (módulo RL tabular)
├── Examples/
├── PlutoStartup/
└── RLbook2020trimmed.pdf
```

---

## Flujo de trabajo obligatorio

### Paso 1: Leer el skill antes de actuar
Siempre leer `SKILLS.md` antes de cualquier conversión o manipulación de archivos.

### Paso 2: Para cada capítulo
1. Leer el `.jl` correspondiente
2. Convertirlo a `.ipynb` usando el skill de conversión (ver `SKILLS.md`)
3. Verificar que el notebook resultante ejecuta sin errores (`jupyter nbconvert --to notebook --execute`)
4. Mover el `.jl` original a `_julia_original/Chapter-XX/`

### Paso 3: Módulos de utilidades
Los módulos `ApproximationUtils.jl`, `NonTabularRL.jl`, `TabularRL.jl` deben:
- Convertirse a módulos Python equivalentes en `utils/`
- Los `.jl` moverse a `_julia_original/modules/`

### Paso 4: Archivos de infraestructura Julia
Mover a `_julia_original/infra/`:
- `setup.jl`, `update_packages.jl`, `PlutoStartup.jl`, `PlutoStartup/`, `start.sh`, `update.sh`, `setup.sh`

---

## Reglas estrictas

- **NUNCA** usar `rm` sobre archivos `.jl`. Solo `mv` hacia `_julia_original/`.
- **NUNCA** sobreescribir un `.ipynb` existente sin respaldo previo.
- **SIEMPRE** mantener el orden de celdas del original (Markdown → Code → Output).
- **SIEMPRE** incluir en la primera celda del notebook:
  ```python
  # Capítulo X: [Título]
  # Migrado desde Julia/Pluto — IPD446 UTFSM
  # Original: Chapter_XX_*.jl
  ```
- Si un capítulo falla al ejecutar, documentarlo en `MIGRATION_LOG.md` y continuar con el siguiente.

---

## Prioridad de conversión

1. Chapter-03 (actualmente seleccionado — Finite Markov Decision Processes)
2. Chapter-02 (Multi-armed Bandits)
3. Chapter-12 (Eligibility Traces)
4. Chapter-13 (Policy Gradient Methods)
5. Chapters 01, 04–11 (en orden)

---

## Convenciones Python

- Python ≥ 3.10
- Librerías base: `numpy`, `matplotlib`, `seaborn`, `pandas`, `scipy`
- Para RL: preferir implementaciones propias (no gym/stable-baselines salvo que el original lo use)
- Estilo: celdas pequeñas y bien comentadas, una idea por celda
- Plots: `matplotlib` con `plt.style.use('seaborn-v0_8')` o `'ggplot'`
- Seed reproducibilidad: `np.random.seed(42)` al inicio de cada experimento

---

## Mapeo Julia → Python frecuente

| Julia | Python |
|-------|--------|
| `using Plots` | `import matplotlib.pyplot as plt` |
| `using Statistics` | `import numpy as np` (mean, std, etc.) |
| `struct Env` | `class Env:` |
| `mutable struct` | `@dataclass` o `class` con `__init__` |
| `@bind` (Pluto) | Celda separada con parámetro fijo + comentario |
| `println()` | `print()` |
| `zeros(n,m)` | `np.zeros((n,m))` |
| `rand()` | `np.random.rand()` |
| `argmax(v)` | `np.argmax(v)` |
| `1:n` (índices) | `range(n)` o `np.arange(n)` (⚠️ 0-indexed) |
| Pluto reactivity | Celdas secuenciales estándar Jupyter |

---

## Output esperado al finalizar

```
IPD446/
├── Chapter-01/
│   └── Chapter_01_Introduction_notebook.ipynb   ✅
├── Chapter-02/
│   └── Chapter_02_Multi_armed_Bandits.ipynb     ✅
│   └── parameter_studies/                       (mantener)
├── ...
├── utils/
│   ├── tabular_rl.py
│   ├── nontabular_rl.py
│   └── approximation_utils.py
├── _julia_original/                             (archivos .jl movidos aquí)
│   ├── Chapter-01/ ... Chapter-13/
│   ├── modules/
│   └── infra/
├── MIGRATION_LOG.md                             (creado durante migración)
├── README.md                                    (actualizar con instrucciones Python)
└── RLbook2020trimmed.pdf                        (conservar)
```

Además de lo anterior: traduce todo el contenido al español y agrega al inicio de cada notebook una celda Markdown con los objetivos de aprendizaje del capítulo (qué sabrá hacer el estudiante al terminar, conceptos clave, y referencia al libro Sutton & Barto). Luego procede con "Ambas por etapas.