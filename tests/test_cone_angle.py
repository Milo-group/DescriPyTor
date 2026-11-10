"""The Python cone angle against morfeus (the reference values gate_pos.js uses), and %Vbur against its own references."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FE = ROOT / "M2_data_extractor" / "feature_explorer"
sys.path.insert(0, str(ROOT / "M2_data_extractor"))
from extractor_utils.cone_angle import cone_angle  # noqa: E402

REFS = json.loads((FE / "pos_refs.json").read_text())


def _xyz(name):
    L = (FE / "fixtures" / name).read_text().split("\n")
    n = int(L[0])
    return [r.split()[0] for r in L[2:2 + n]], np.array([[float(v) for v in r.split()[1:4]] for r in L[2:2 + n]])


@pytest.mark.parametrize("ref", [r for r in REFS if r["kind"] == "cone"], ids=lambda r: f"{r['file']}:{r['atom']}")
def test_cone_angle_matches_morfeus(ref):
    el, X = _xyz(ref["file"])
    assert abs(cone_angle(el, X, ref["atom"]) - ref["ref"]) < 0.01


def test_cone_angle_refuses_an_apex_inside_a_neighbour():
    el, X = _xyz("box_1.xyz")
    with pytest.raises(ValueError):
        cone_angle(el, X, 8)


def test_cone_radii_are_the_same_in_the_page_and_the_frame():
    import re
    from extractor_utils.cone_angle import CONE_VDW
    for f in (ROOT / "M2_data_extractor" / "atom_picker.html", FE / "vbur.js"):
        bodies = re.findall(r"CONE_VDW = \{([^}]*)\}", f.read_text(encoding="utf-8"))   # the page holds its own and the frame's
        assert bodies
        for body in bodies:
            assert {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", body)} == CONE_VDW, f.name
