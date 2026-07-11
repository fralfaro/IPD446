# Migration Log — IPD446 Julia → Python

Fecha: 2026-07-10  
Herramienta: `tools/pluto_to_jupyter.py` (parser de celdas Pluto por `Cell order`).  
Flujo: CLAUDE.md + SKILLS.md.

## Estado global — Etapa 1 (pasada mecánica)

Objetivo de la Etapa 1: **cobertura completa + estructura + Markdown 100% fiel + notebooks que ejecutan**. 
El código Julia no trivial se conserva como bloque comentado (no-op ejecutable) dentro de cada celda, 
marcado para la traducción real de la Etapa 2. Ningún `.jl` fue eliminado: todos están en `_julia_original/`.

| Cap | Título | Celdas | Markdown | Código auto-traducible | Código complejo (Julia preservado) | Infra Pluto | Ejecuta |
|-----|--------|-------:|---------:|-----------------------:|------------------------------------:|------------:|:-------:|
| 01 | Introduction | 18 | 14 | 0 | 0 | 3 | ✅ OK |
| 02 | Multi-armed Bandits | 189 | 54 | 3 | 116 | 15 | ✅ OK |
| 03 | Finite Markov Decision Processes | 49 | 43 | 0 | 1 | 4 | ✅ OK |
| 04 | Dynamic Programming | 151 | 49 | 17 | 74 | 10 | ✅ OK |
| 05 | Monte Carlo Methods | 199 | 68 | 8 | 107 | 15 | ✅ OK |
| 06 | Temporal-Difference Learning | 228 | 88 | 11 | 106 | 22 | ✅ OK |
| 07 | n-Step Bootstrapping | 142 | 51 | 7 | 69 | 14 | ✅ OK |
| 08 | Planning & Learning with Tabular Methods | 163 | 38 | 6 | 108 | 10 | ✅ OK |
| 09 | On-policy Prediction with Approximation | 187 | 55 | 0 | 109 | 22 | ✅ OK |
| 10 | On-policy Control with Approximation | 244 | 70 | 0 | 156 | 17 | ✅ OK |
| 11 | Off-policy Methods with Approximation | 188 | 63 | 6 | 101 | 17 | ✅ OK |
| 12 | Eligibility Traces | 241 | 92 | 3 | 106 | 39 | ✅ OK |
| 13 | Policy Gradient Methods | 425 | 84 | 11 | 275 | 54 | ✅ OK |
| — | **TOTAL** | **2424** | **769** | **72** | **1328** | **242** | **13/13** |

**Leyenda de columnas de código:**
- *auto-traducible*: celda simple; traducción diferida a Etapa 2 para no romper la ejecución por dependencias.
- *código complejo*: `struct`/macros/multiple-dispatch/GPU/plotting Pluto → Julia original preservado como comentario, con cabecera `[JULIA ORIGINAL — pendiente de traducción manual (Etapa 2)]`.
- *infra Pluto*: `using`/`@bind`/`PlutoUI`/`TableOfContents` → no-op.

Todos los notebooks **ejecutan de principio a fin sin errores** (verificado con 
`jupyter nbconvert --to notebook --execute`, kernel `ipd446`, timeout 300s).

## Movimientos de archivos

- Notebooks `.jl` → `_julia_original/Chapter-XX/`
- Módulos `ApproximationUtils.jl/`, `NonTabularRL.jl/`, `TabularRL.jl/` → `_julia_original/modules/`
- Infra (`setup.jl`, `update_packages.jl`, `PlutoStartup.jl`, `PlutoStartup/`, `start.sh`, `update.sh`, `setup.sh`) → `_julia_original/infra/`
- `Examples/` (solo scripts Julia, fuera del flujo) → `_julia_original/Examples/`

## Módulos Python (`utils/`)

- `utils/tabular_rl.py` — **núcleo funcional**: `TabularMDP`/`TabularMRP`, gridworlds, 
  programación dinámica (policy/value iteration v y q), políticas, random walk. Verificado 
  contra los valores del Ejemplo 4.1 (gridworld 4×4) y 6.2 (random walk).
- `utils/approximation_utils.py` — aproximación lineal (state aggregation, polinomial, Fourier). GPU/FCANN → Etapa 2.
- `utils/nontabular_rl.py` — gradient MC y TD(0) semi-gradiente. Control con aproximación → Etapa 2.

## Etapa 2 — profundización a Python ejecutable (capítulos prioritarios)

Orden de prioridad (CLAUDE.md): **3 → 2 → 12 → 13 → 1 → 4–11**. Los 5 capítulos prioritarios
se tradujeron a Python **genuinamente ejecutable**, reproduciendo los experimentos y figuras del
libro. Todos verificados con `nbconvert --execute` (exit 0, sin errores de celda). El Markdown
(teoría/LaTeX/ejercicios) se mantuvo intacto en todos.

| Cap | Estado | Figuras | Notas |
|-----|:------:|:-------:|-------|
| **03** Finite MDPs | ✅ ejecutable | 1 | Factor de descuento episódico; capítulo teórico. |
| **02** Multi-armed Bandits | ✅ ejecutable | 10 | Figuras 2.1–2.6 (ε-greedy, optimista, UCB, gradient bandit, estudio de parámetros) + extras. Promedios vectorizados con numpy (n=2000). ~13 s. |
| **12** Eligibility Traces | ✅ ejecutable | 6 | Random walk 19 estados: Fig 12.2/12.3/12.6/12.8 (λ-return offline, n-step TD, TD(λ) acumulativo, True Online TD(λ)) + semivida + cota 12.8. ~20 s. Control con tile coding (Sarsa(λ)) y versiones NN → omitidos y documentados. |
| **13** Policy Gradient | ✅ ejecutable | 6 | Short corridor: J(θ) (óptimo interior ≈ −11.6), REINFORCE (Fig 13.1), REINFORCE con baseline (Fig 13.2), actor-critic. Política softmax lineal. ~2:40 min. Sección 13.6 (Cartpole/Mountain Car con red neuronal FCANN) → omitida y documentada. |
| **01** Introduction | ✅ ejecutable | — | Capítulo íntegramente teórico; limpiado de infra Pluto. |

**Convención en los notebooks de Etapa 2:** los sliders interactivos de Pluto se convirtieron en
parámetros fijos con comentario `# [PLUTO-INTERACTIVE: ...]`; las celdas fuera de alcance (redes
neuronales FCANN/GPU, benchmarks, visualizaciones HTML de Pluto) quedan como comentario
`# [omitido en la migración: <motivo>]` con referencia al original en `_julia_original/`.

### Pendiente (fuera del alcance prioritario acordado)
Capítulos **4–11** permanecen en estado Etapa 1 (estructura + Markdown fiel + código Julia
preservado como comentario ejecutable). Su profundización a Python ejecutable sigue el mismo
patrón que los capítulos ya completados.
