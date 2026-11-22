import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for path in (HOLDEM / "bot", HOLDEM):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
