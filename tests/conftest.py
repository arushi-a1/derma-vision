import sys
from pathlib import Path

# Make the package importable when running `pytest` from the repo root,
# and let test modules share the synthetic-image helpers.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
