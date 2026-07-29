"""
Headless runner for Phase2_Model_Training.ipynb.

Same one-time ArcGIS Pro environment setup as Phase 1's runner (clone the
default environment, `pip install nbclient nbformat ipykernel`, register the
clone as a Jupyter kernel) -- see phase1_dataset_prep/run_phase1_notebook.py
for the full instructions.

Usage:
    python run_phase2_notebook.py [--notebook PATH] [--data-dir PATH] [--kernel NAME]

Executes every cell in order using nbclient (falling back to nbconvert's
ExecutePreprocessor if nbclient isn't importable), and writes a copy with
all outputs filled in as <name>_executed.ipynb.

--data-dir injects a new code cell right after the bootstrap cell that
overwrites DATA_DIR, so you don't have to hand-edit the notebook's hardcoded
path every time you point it at a different Phase 1 output folder.

If a cell errors out (e.g. arcgis unavailable, or Phase 1 hasn't been run
yet), everything that ran successfully up to that point is still saved, so
you can open the partial notebook and see the actual traceback inside the
failing cell's output.
"""
import argparse
import sys
from pathlib import Path

import nbformat


def find_bootstrap_cell_index(nb):
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "DATA_DIR = Path(" in cell.source:
            return i
    raise ValueError("Could not find the bootstrap cell (expected a line containing 'DATA_DIR = Path(').")


def inject_data_dir_override(nb, data_dir: str):
    idx = find_bootstrap_cell_index(nb)
    override_cell = nbformat.v4.new_code_cell(
        source=(
            f"# --data-dir override injected by run_phase2_notebook.py\n"
            f"DATA_DIR = Path(r\"{data_dir}\")\n"
            f"print('DATA_DIR overridden ->', DATA_DIR)"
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
        default=Path(__file__).resolve().parent / "Phase2_Model_Training.ipynb",
        help="Path to the notebook to run (default: Phase2_Model_Training.ipynb next to this script).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override the notebook's DATA_DIR (Phase 1 output folder) without editing the notebook file.",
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

    if args.data_dir:
        inject_data_dir_override(nb, args.data_dir)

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
