"""
Headless runner for Phase1_Dataset_Preparation.ipynb.

ArcGIS Pro's default `arcgispro-py3` environment is read-only, so before
this script will run you need a one-time environment setup:

    1. Package Manager -> Environment Manager -> Clone the default environment
    2. With the clone active, install: nbclient nbformat ipykernel
    3. Register that clone as a Jupyter kernel:
           python -m ipykernel install --user --name python3
    4. Always launch this script from Pro's Python Command Prompt with that
       cloned environment active.

Usage:
    python run_phase1_notebook.py [--notebook PATH] [--base-dir PATH] [--kernel NAME]

Executes every cell in order using nbclient (falling back to nbconvert's
ExecutePreprocessor if nbclient isn't importable), and writes a copy with
all outputs filled in as <name>_executed.ipynb -- open that afterward to see
every print() summary without re-running anything.

--base-dir injects a new code cell right after the bootstrap cell that
overwrites BASE, so you don't have to hand-edit the notebook's hardcoded
path every time you point it at a different project folder.

If a cell errors out (e.g. a missing dataset folder), everything that ran
successfully up to that point is still saved, so you can open the partial
notebook and see the actual traceback inside the failing cell's output.
"""
import argparse
import sys
from pathlib import Path

import nbformat


def find_bootstrap_cell_index(nb):
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "BASE = Path(" in cell.source:
            return i
    raise ValueError("Could not find the bootstrap cell (expected a line containing 'BASE = Path(').")


def inject_base_override(nb, base_dir: str):
    idx = find_bootstrap_cell_index(nb)
    override_cell = nbformat.v4.new_code_cell(
        source=(
            f"# --base-dir override injected by run_phase1_notebook.py\n"
            f"BASE = Path(r\"{base_dir}\")\n"
            f"BASE.mkdir(parents=True, exist_ok=True)\n"
            f"import os\nos.chdir(BASE)\n"
            f"import sys\n"
            f"if str(BASE) not in sys.path:\n"
            f"    sys.path.insert(0, str(BASE))\n"
            f"print('BASE overridden ->', BASE)"
        )
    )
    nb.cells.insert(idx + 1, override_cell)


def execute_with_nbclient(nb, kernel_name, notebook_dir):
    from nbclient import NotebookClient

    client = NotebookClient(nb, kernel_name=kernel_name, resources={"metadata": {"path": str(notebook_dir)}})
    client.execute()


def execute_with_nbconvert(nb, kernel_name, notebook_dir):
    from nbconvert.preprocessors import ExecutePreprocessor

    ep = ExecutePreprocessor(kernel_name=kernel_name)
    ep.preprocess(nb, {"metadata": {"path": str(notebook_dir)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--notebook",
        type=Path,
        default=Path(__file__).resolve().parent / "Phase1_Dataset_Preparation.ipynb",
        help="Path to the notebook to run (default: Phase1_Dataset_Preparation.ipynb next to this script).",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Override the notebook's BASE path without editing the notebook file.",
    )
    parser.add_argument(
        "--kernel",
        type=str,
        default="python3",
        help="Jupyter kernel name to execute with (default: python3).",
    )
    args = parser.parse_args()

    if not args.notebook.exists():
        print(f"Notebook not found: {args.notebook}", file=sys.stderr)
        sys.exit(1)

    nb = nbformat.read(args.notebook, as_version=4)

    if args.base_dir:
        inject_base_override(nb, args.base_dir)

    print(f"Executing {args.notebook} with kernel '{args.kernel}' ...")
    try:
        try:
            execute_with_nbclient(nb, args.kernel, args.notebook.parent)
            print("Executed via nbclient.")
        except ImportError:
            print("nbclient not available, falling back to nbconvert.ExecutePreprocessor ...")
            execute_with_nbconvert(nb, args.kernel, args.notebook.parent)
            print("Executed via nbconvert.")
    except Exception as exc:
        print(f"\nExecution stopped early: {exc}", file=sys.stderr)
        print("Saving partial output so you can inspect the failing cell's traceback ...", file=sys.stderr)
    finally:
        out_path = args.notebook.with_name(args.notebook.stem + "_executed.ipynb")
        nbformat.write(nb, out_path)
        print(f"Saved executed notebook -> {out_path}")


if __name__ == "__main__":
    main()
