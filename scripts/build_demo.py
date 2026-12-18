"""
Re-run the pipeline on the bundled samples and save the results in demo/index.html.

Usage, from the project root with the backend environment active:
  python scripts/build_demo.py
"""

import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo" / "index.html"
SAMPLES = {
    "Iris": "iris.csv",
    "Wine": "wine.csv",
    "Diabetes": "diabetes.csv",
    "Random numbers": "random_baseball.csv",
}

os.environ["GROQ_API_KEY"] = ""  # the demo always shows the built-in report
sys.path.insert(0, str(ROOT / "backend"))
from core.pipeline import run_pipeline  # noqa: E402


def main():
    runs = {}
    for name, filename in SAMPLES.items():
        with contextlib.redirect_stdout(io.StringIO()):
            runs[name] = run_pipeline(str(ROOT / "backend" / "sample_data" / filename))
        print(f"{name:<15} {runs[name]['best_model']:<20} F1 {runs[name]['supervised_results'][runs[name]['best_model']]['mean']:.4f}")

    data = json.dumps(runs).replace("<", "\\u003c")
    html, replaced = re.subn(r"^const runs = .*$", lambda _: f"const runs = {data}", DEMO.read_text("utf-8"), flags=re.M)
    if replaced != 1:
        sys.exit("demo/index.html must contain exactly one 'const runs = …' line.")
    DEMO.write_text(html, "utf-8")


if __name__ == "__main__":
    main()
