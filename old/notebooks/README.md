# Model Selection notebook

Run all cells in model_selection.ipynb from the `old/` or `old/notebooks/` directory. From the repository root, install the main dependencies with `uv sync --locked`, then optional dependencies with `uv pip install --python .venv/Scripts/python.exe -r old/notebooks/requirements.txt`.

The notebook exercises the actual retrieval classes on a small illustrative corpus and recomputes the six-model validation ranking from the team's dated Drive snapshot, without rerunning the full benchmark. Figures and source CSVs are in model_selection_assets. See the notebook for the source links and provenance limitations. No test scores are used for selection.
