"""Turn 02_analisis.py (# %% cells) into an executed notebook: analisis_ihk.ipynb."""
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).parent
src = (root / "02_analisis.py").read_text(encoding="utf-8")
cells = []
for header, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", src, flags=re.M | re.S):
    body = body.strip("\n")
    if header:
        cells.append(nbformat.v4.new_markdown_cell(re.sub(r"^# ?", "", body, flags=re.M)))
    else:
        cells.append(nbformat.v4.new_code_cell(body))

nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(root)}}).execute()
nbformat.write(nb, root / "analisis_ihk.ipynb")
print(f"wrote analisis_ihk.ipynb ({len(cells)} cells, executed)")
