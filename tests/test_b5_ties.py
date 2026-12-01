"""B5_margin, locB5_runnerup and loc_B5_tieavg (sterimol_utils.b5_ties, calc_sterimol(margins=True), metal_complex.sterimol).

loc_B5 is the distance along the axis of the single atom that wins B5. When a far-off atom wins by a few hundredths of an angstrom,
loc_B5 can jump by angstroms between conformers or programs.
The margin says when that can happen; the tie-average is a continuous reading.

- b5_ties is sliced from the module text (sterimol_utils imports rdkit; see test_sterimol_loc_b1) and checked on numbers.
- metal_complex.sterimol: the per-atom winner is the reported B5 atom and B5, and the existing keys are unchanged in kind.
"""
import ast, os, sys
from pathlib import Path
import numpy as np
try:
    from pytest import skip
except ImportError:                                              # run as a script without pytest
    def skip(msg): raise SystemExit("skip: " + msg)

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "M2_data_extractor/extractor_utils/sterimol_utils.py").read_text(encoding="utf-8")


def _b5_ties():
    node = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "b5_ties")
    ns = {"np": np}; exec(compile(ast.Module([node], []), "b5_ties", "exec"), ns); return ns["b5_ties"]


def test_b5_ties_numbers():
    f = _b5_ties()
    r = f([4.00, 3.97, 2.0], [4.11, 1.64, 0.5])                         # runner-up 0.03 below: weight 0.4
    assert abs(r["B5_margin"] - 0.03) < 1e-12 and r["locB5_runnerup"] == 1.64
    assert abs(r["loc_B5_tieavg"] - (4.11 + 0.4 * 1.64) / 1.4) < 1e-12
    r = f([4.0, 3.0], [4.0, 1.0]); assert r["loc_B5_tieavg"] == 4.0     # outside delta: the winner alone
    r = f([4.0], [2.5]); assert r["B5_margin"] == float("inf") and np.isnan(r["locB5_runnerup"]) and r["loc_B5_tieavg"] == 2.5


def test_metal_complex_path():
    sys.path.insert(0, str(ROOT)); from M2_data_extractor import metal_complex as mc
    rng = np.random.default_rng(0); coords = np.r_[[[0, 0, 0], [0, 0, 1.5]], rng.normal(0, 1.2, (8, 3)) + [0, 0, 3.0]]
    symbols = ["C"] * len(coords); radii = [1.7] * len(coords)
    s = mc.sterimol(symbols, coords, 1, 2, radii)
    assert s is not None and s["B5_margin"] >= 0
    along = (coords[s["atoms"]] - coords[0]) @ s["axis"]
    assert along.min() - 1e-9 <= s["loc_B5_tieavg"] <= along.max() + 1e-9
    assert abs(s["loc_B5"] - (coords[s["b5_atom"]] - coords[0]) @ s["axis"]) < 1e-9          # the winner is the reported B5 atom
    for k in ("B1", "B5", "L", "theta", "angle"): assert isinstance(s[k], float)




if __name__ == "__main__":
    test_b5_ties_numbers(); test_metal_complex_path()
    print("all pass")
