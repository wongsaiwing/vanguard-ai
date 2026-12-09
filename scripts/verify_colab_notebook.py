"""Validate Train_Vanguard_AI_Colab.ipynb schema, syntax, and local cell dry-run compatibility."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb_path = root / "notebooks" / "Train_Vanguard_AI_Colab.ipynb"
    nb = nbf.read(nb_path, as_version=4)
    nbf.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 8, f"Expected >= 8 code cells, got {len(code_cells)}"
    assert len(md_cells) >= 2, f"Expected >= 2 markdown cells, got {len(md_cells)}"

    for idx, cell in enumerate(code_cells, 1):
        compile(cell.source, filename=f"{nb_path.name}:code_cell_{idx}", mode="exec")

    # Execute Cells 1..3 (GPU check, package verify, engine benchmark) in an isolated namespace
    ns: dict = {}
    for cell_idx in (0, 1, 2):
        exec(compile(code_cells[cell_idx].source, f"cell_{cell_idx}", "exec"), ns)

    assert "VanguardEngine" in ns
    assert "RECOMMENDED_PRESET" in ns
    print(
        f"Colab notebook '{nb_path.name}' passed nbformat validation, "
        f"all {len(code_cells)} code cells compiled cleanly, and setup/benchmark cells executed cleanly!"
    )


if __name__ == "__main__":
    main()
