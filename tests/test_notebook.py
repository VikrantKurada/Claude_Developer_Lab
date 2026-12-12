"""
Tests for all_lessons.ipynb and the notebook support in lab/notebook.py.

The notebook is generated from the lesson files, so the most useful check is that
it is CURRENT: if a lesson changes and nobody rebuilds the notebook, this test
fails and says how to fix it (python run.py notebook).

    python -m unittest tests.test_notebook -v
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lab.notebook import (  # noqa: E402
    NOTEBOOK_NAME,
    _with_preamble,
    in_notebook,
    notebook_friendly_asyncio,
    notebook_text,
)
from run import find_lessons  # noqa: E402


class NotebookFile(unittest.TestCase):
    def setUp(self) -> None:
        self.path = ROOT / NOTEBOOK_NAME
        self.assertTrue(self.path.exists(), f"{NOTEBOOK_NAME} is missing: run  python run.py notebook")
        self.notebook = json.loads(self.path.read_text(encoding="utf-8"))

    def test_notebook_matches_the_lesson_files(self) -> None:
        # Only the cells' text is compared. Saving the notebook after running
        # cells adds outputs, run counts and kernel details; those are fine.
        def cells(notebook: dict) -> list[tuple]:
            return [(c["cell_type"], c["id"], "".join(c["source"])) for c in notebook["cells"]]

        expected = json.loads(notebook_text(find_lessons(), ROOT))
        self.assertTrue(
            cells(self.notebook) == cells(expected),
            f"The cells of {NOTEBOOK_NAME} differ from lessons/ (a lesson changed, or a "
            f"cell was edited in the notebook): run  python run.py notebook",
        )

    def test_one_code_cell_per_lesson_plus_setup(self) -> None:
        code_ids = [c["id"] for c in self.notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(code_ids[0], "setup")
        self.assertEqual(len(code_ids) - 1, len(find_lessons()))

    def test_every_code_cell_compiles(self) -> None:
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                with self.subTest(cell=cell["id"]):
                    compile("".join(cell["source"]), cell["id"], "exec")


class Preamble(unittest.TestCase):
    def test_goes_after_docstring_and_future_import(self) -> None:
        code = '"""Doc."""\n\nfrom __future__ import annotations\n\nimport os\n'
        result = _with_preamble(code, "lessons/01_x/01_y.py")
        compile(result, "cell", "exec")              # a misplaced line would be a SyntaxError
        self.assertLess(result.index("from __future__"), result.index("__file__ ="))
        self.assertLess(result.index("__file__ ="), result.index("import os"))


class NotebookSupport(unittest.TestCase):
    def test_not_a_notebook_here(self) -> None:
        self.assertFalse(in_notebook())

    def test_asyncio_run_works_inside_a_running_loop(self) -> None:
        async def answer() -> int:
            return 42

        async def cell() -> int:                     # stands in for a notebook cell
            with notebook_friendly_asyncio():
                return asyncio.run(answer())         # would raise RuntimeError without the helper

        self.assertEqual(asyncio.run(cell()), 42)

    def test_exceptions_come_back_and_asyncio_is_restored(self) -> None:
        original = asyncio.run

        async def fail() -> None:
            raise ValueError("from the coroutine")

        async def cell() -> None:
            with notebook_friendly_asyncio():
                asyncio.run(fail())

        with self.assertRaises(ValueError):
            asyncio.run(cell())
        self.assertIs(asyncio.run, original)


if __name__ == "__main__":
    unittest.main()
