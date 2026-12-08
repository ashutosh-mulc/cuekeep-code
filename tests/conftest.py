import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Tests never write into the repo's runs/: every run folder (and every subprocess's) goes to a temp folder.
os.environ["CUEKEEP_RUNS"] = tempfile.mkdtemp(prefix="cuekeep-test-runs-")
