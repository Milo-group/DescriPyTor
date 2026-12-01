"""sterimol_utils imports on its own as M2_data_extractor.extractor_utils.sterimol_utils, without data_extractor first
putting extractor_utils/ on sys.path (it used to fail with "No module named 'bond_graph'")."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A fresh interpreter with only the package root on the path; an editable install of another checkout is hidden.
CODE = f"""
import sys
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in (type(f).__module__ + repr(f)).lower()]
sys.path[:] = [{str(ROOT)!r}] + [p for p in sys.path if p not in ("", ".") and "extractor_utils" not in p]
from M2_data_extractor.extractor_utils import sterimol_utils
assert sterimol_utils.__file__.startswith({str(ROOT)!r}), sterimol_utils.__file__
assert callable(sterimol_utils.diameter_vertex_path) and callable(sterimol_utils.calc_sterimol)
"""


def test_sterimol_utils_imports_on_its_own():
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, cwd=str(ROOT.parent))
    assert r.returncode == 0, r.stderr[-2000:]
