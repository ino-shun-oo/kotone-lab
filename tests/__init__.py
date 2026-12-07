"""Kotone QA test suite (stdlib unittest; also runnable with pytest).

Run from the repository root:  python -m unittest discover -s tests -t .
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "benchmarks", ROOT / "src"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Temporary files go to <repo>/.tmp only.
TMP = ROOT / ".tmp" / "tests"
