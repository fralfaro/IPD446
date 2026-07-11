# Reinforcement-Learning-Sutton-Barto-Exercise-Solutions

Chapter notes and exercise solutions for Reinforcement Learning: An Introduction, 2nd edition
by Richard S. Sutton and Andrew G. Barto.  The book in its entirety can be found here: http://www.incompleteideas.net/book/the-book-2nd.html

---

## Python Setup (IPD446 UTFSM — migración desde Julia/Pluto)

Este repositorio está siendo migrado de **Julia/Pluto** a **Python/Jupyter**. Los 13
capítulos ya existen como notebooks `.ipynb` (`Chapter-XX/Chapter_XX_*.ipynb`). Ver el
estado detallado en [`MIGRATION_LOG.md`](MIGRATION_LOG.md).

> **Estado:** Etapa 1 completa (estructura + Markdown 100% fiel + notebooks que ejecutan;
> el código Julia no trivial se conserva comentado dentro de cada celda). La Etapa 2
> traduce a Python ejecutable los capítulos por orden de prioridad (3, 2, 12, 13, 1, …).

### Requisitos
- Python ≥ 3.10
- Dependencias:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib seaborn pandas scipy jupyter nbformat nbconvert ipykernel
```

### Ejecutar los notebooks
```bash
source .venv/bin/activate
jupyter notebook          # abrir Chapter-XX/Chapter_XX_*.ipynb
```

### Módulos de utilidades
Los paquetes Julia se reimplementan en [`utils/`](utils/):
`tabular_rl.py`, `nontabular_rl.py`, `approximation_utils.py`.

### Herramientas de migración
El conversor Pluto→Jupyter está en [`tools/pluto_to_jupyter.py`](tools/pluto_to_jupyter.py).

### Archivos Julia originales
Todos los `.jl` originales se conservan intactos en [`_julia_original/`](_julia_original/)
(capítulos, `modules/`, `infra/`, `Examples/`) — nunca se eliminan.

Las instrucciones originales de Julia/Pluto se mantienen más abajo por referencia histórica.

---

The notes are mostly in the format of [Pluto Notebooks](https://plutojl.org) which are interactive HTML notebooks that use the [Julia Programming Language](https://julialang.org).  If you follow the [installation instructions](https://julialang.org/downloads) to set up Julia on your system, then you can run the notebooks locally, use the interactive features, and edit them as desired.  Otherwise, there are [static HTML exports](https://jekyllstein.github.io/Reinforcement-Learning-Sutton-Barto-Exercise-Solutions/) of the notebooks.  See below for further details on accessing the static exports and running the notebooks locally.

## Videos from Online Meeting Discussing Notes

[Reinforcement Learning Tutorial Meetings - YouTube](https://youtube.com/playlist?list=PLYqXmZaxvwmy2CNaK-DLailou1VIU1UZn&si=bua2TF2lSU3KTxM6)

These videos were recorded during meetup group online meetings.  See the playlist and individual video descriptions for links to future meetings.

## View static exports of notebooks at https://jekyllstein.github.io/Reinforcement-Learning-Sutton-Barto-Exercise-Solutions/

If you view a notebook in your web browser, there will be instructions on how to download the individual file and run the notebook locally.

*Note: Not all notebooks are available here.  I am editing them to allow proper export and will be adding chapters one at a time.

## Running Notebooks Locally

To access all the notebooks there is a startup environment to conveniently set up Pluto and open a web browser to explore notebooks in any directory.  Follow the instructions below:

1. Clone this repository
2. Open a terminal in the root folder of the repository and run julia with the following command: 

```shell
julia --threads auto -e 'using Pkg; Pkg.a
ctivate("PlutoStartup"); Pkg.instantiate(); using PlutoStartup'
```

You can also run `./start.sh` which will execute the same command.  Note that this assumes that the julia command is in your environmental variables.  If not, then `julia` can be replaced with the path to the executable or whatever symbolic link name you are using to access your julia installation. If you follow the installation instructions on the Julia homepage then it should already be set up to run this way.