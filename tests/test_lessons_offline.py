"""
Run every lesson on the offline back end and check that it finishes cleanly.

WHAT THIS TEST DOES AND DOES NOT PROVE
--------------------------------------
With scripted replies there is no model in the picture, so this checks the CODE
AROUND the model: imports, loops, parsing, hooks, printing. It proves that each
lesson runs from start to finish. It does not prove anything about how good a
model's answers are; that needs an evaluation (lessons/07).

Run it with:

    python -m unittest discover -s tests -v

or from VS Code: Testing panel, or Terminal > Run Task > "Lab: run the tests".
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run import find_lessons  # noqa: E402  (run.py lives at the project root)


class LessonsRunOffline(unittest.TestCase):
    """One sub-test per lesson, so a failure names the lesson that broke."""

    def test_every_lesson_finishes(self) -> None:
        lessons = find_lessons()
        self.assertTrue(lessons, "no lessons were found under lessons/")

        env = dict(os.environ)
        env["LAB_PROVIDER"] = "offline"                 # scripted replies, no model
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"            # no __pycache__ in lesson folders

        for lesson in lessons:
            with self.subTest(lesson=lesson.number, title=lesson.title):
                result = subprocess.run(
                    [sys.executable, str(lesson.path)],
                    cwd=ROOT, env=env, capture_output=True, text=True,
                    stdin=subprocess.DEVNULL,
                    encoding="utf-8", errors="replace", timeout=120,
                )
                self.assertEqual(
                    result.returncode, 0,
                    f"lesson {lesson.number} exited with {result.returncode}\n"
                    f"--- last output ---\n{result.stdout[-1500:]}\n"
                    f"--- errors ---\n{result.stderr[-1500:]}",
                )
                self.assertIn("Key points", result.stdout,
                              f"lesson {lesson.number} did not reach its closing summary")


if __name__ == "__main__":
    unittest.main()
