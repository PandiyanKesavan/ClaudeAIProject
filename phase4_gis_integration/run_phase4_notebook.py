"""
Headless runner for Phase4_GIS_Integration.ipynb.

Steps 1 and 3 (arcpy) require ArcGIS Pro's Python environment, the same way
Phases 1-2's notebooks do -- see
phase1_dataset_prep/run_phase1_notebook.py's docstring for the one-time
clone/environment setup. Step 2 (aggregation) runs anywhere.

Usage:
    python run_phase4_notebook.py [--notebook PATH] [--image-locations PATH]
        [--road-network PATH] [--kernel NAME]

Executes every cell in order using nbclient (falling back to nbconvert's
ExecutePreprocessor if nbclient isn't importable), and writes a copy with
all outputs filled in as <name>_executed.ipynb.

--image-locations / --road-network inject cells right after the bootstrap
cell that overwrite IMAGE_LOCATIONS_CSV / ROAD_NETWORK_FC, so you don't
have to hand-edit the notebook's hardcoded paths every time.

If a cell errors out, everything that ran successfully up to that point is
still saved, so you can open the partial notebook and see the actual
traceback inside the failing cell's output.
"""
import argparse
import sys
from pathlib import Path

import nbformat


def find_step1_cell_index(nb):
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "IMAGE_LOCATIONS_CSV = PHASE4_BASE" in cell.source:
            return i
    raise ValueError("Could not find Step 1's cell (expected a line containing 'IMAGE_LOCATIONS_CSV = PHASE4_BASE').")


def inject_overrides(nb, image_locations: str, road_network: str):
    idx = find_step1_cell_index(nb)
    lines = ["# path overrides injected by run_phase4_notebook.py"]
    if image_locations:
        lines.append(f'IMAGE_LOCATIONS_CSV = Path(r"{image_locations}")')
    if road_network:
        lines.append(f'ROAD_NETWORK_FC = r"{road_network}"')
    lines.append("print('IMAGE_LOCATIONS_CSV ->', IMAGE_LOCATIONS_CSV)")
    lines.append("print('ROAD_NETWORK_FC ->', ROAD_NETWORK_FC)")
    override_cell = nbformat.v4.new_code_cell(source="\n".join(lines))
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
        default=Path(__file__).resolve().parent / "Phase4_GIS_Integration.ipynb",
        help="Path to the notebook to run (default: Phase4_GIS_Integration.ipynb next to this script).",
    )
    parser.add_argument("--image-locations", type=str, default=None, help="Override Step 1's IMAGE_LOCATIONS_CSV.")
    parser.add_argument("--road-network", type=str, default=None, help="Override Step 1/3's ROAD_NETWORK_FC.")
    parser.add_argument("--kernel", type=str, default="python3", help="Jupyter kernel name to execute with (default: python3).")
    args = parser.parse_args()

    if not args.notebook.exists():
        print(f"Notebook not found: {args.notebook}", file=sys.stderr)
        sys.exit(1)

    nb = nbformat.read(args.notebook, as_version=4)

    if args.image_locations or args.road_network:
        inject_overrides(nb, args.image_locations, args.road_network)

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
