"""Support the repository's pytest importlib mode for this standalone track."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
