import sys
from pathlib import Path

# The data-prep pipeline lives in scripts/ (not in the package): make it importable for the
# merge/label contract tests, the same way sibling scripts import each other.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
