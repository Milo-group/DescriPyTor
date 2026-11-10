"""The atom picker's pure helpers (M2_data_extractor/atom_picker.html), run in node: the page is one file, so each
function is cut out of it by name and called on its own."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "M2_data_extractor" / "atom_picker.html"
NODE = shutil.which("node")


def _function(src, name):
    """The source of `function name(...) {...}`, by brace count (these helpers hold no braces in strings)."""
    start = re.search(r"\bfunction %s\(" % re.escape(name), src).start()
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[start:j + 1]
    raise ValueError(name)


def _run(names, body):
    if NODE is None:
        pytest.skip("node is not installed")
    src = PAGE.read_text(encoding="utf-8")
    script = "\n".join(_function(src, n) for n in names) + "\n" + body
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_groups_are_checked_when_committed():
    got = _run(["groupProblem"], """
      const f = (key, size, label) => ({ key, size, label });
      console.log(JSON.stringify([
        groupProblem(f("sterimol", 2, "Sterimol  [origin, attached]"), [1, 4]),
        groupProblem(f("sterimol", 2, "Sterimol  [origin, attached]"), [1, 4, 5]),
        groupProblem(f("bond_angle", 0, "Bond angle/dihedral  [3 or 4 atoms]"), [8, 7, 4, 1]),
        groupProblem(f("bond_angle", 0, "Bond angle/dihedral  [3 or 4 atoms]"), [8, 7]),
      ]));""")
    assert got[0] == "" and got[2] == ""
    assert got[1] == "Sterimol takes 2 atoms per group, not 3."
    assert got[3] == "A bond angle takes 3 atoms and a dihedral 4, not 2."


def test_typed_atoms_read_as_groups():
    got = _run(["typedGroups"], """
      console.log(JSON.stringify([typedGroups("23,1,3 23,1,2,3"), typedGroups("1, 4   4 ,1"), typedGroups("1 4 7")]));""")
    assert got == [[["23", "1", "3"], ["23", "1", "2", "3"]], [["1", "4"], ["4", "1"]], [["1", "4", "7"]]]


def test_ring_picks_leave_the_page_one_ring_each():
    got = _run(["exportGroups"], """
      console.log(JSON.stringify([
        exportGroups({ key: "ring_vibration", size: 1 }, [[13], [20]]),
        exportGroups({ key: "charges", size: 1 }, [[1], [4]]),
        exportGroups({ key: "sterimol", size: 2 }, [[1, 4]]),
      ]));""")
    assert got == [[[13], [20]], [1, 4], [[1, 4]]]


def test_picks_made_on_another_molecule_are_named():
    got = _run(["picksThatChanged"], """
      console.log(JSON.stringify([
        picksThatChanged([4, 1, 9], ["C", "C", "O", "N"], ["C", "C", "O", "O"]),
        picksThatChanged([1, 2], [], ["C", "C"]),
      ]));""")
    assert got == [[4, 9], []]




def test_a_field_the_files_cannot_give_says_why():
    got = _run(["fieldMissing"], """
      const NEEDS = { dipole: "dipole", charges: "charges", ring_vibration: "vibrations" };
      let INPUTS = { shared: { dipole: false, vibrations: true, charges: [] } };
      const a = [fieldMissing("sterimol"), fieldMissing("dipole"), fieldMissing("charges"), fieldMissing("ring_vibration")];
      INPUTS = null;
      a.push(fieldMissing("dipole"));
      console.log(JSON.stringify(a));""")
    assert got == ["", "the files in this folder have no dipole", "the files in this folder have no charges", "", ""]


def test_align_picks_and_dihedral_difference():
    got = _run(["cvParseAtoms", "cvCircDiff"], """
      console.log(JSON.stringify([
        cvParseAtoms("1, 2, 5-7 2"),
        cvParseAtoms(""),
        cvCircDiff(170, -170),
        cvCircDiff(10, 40),
      ]));""")
    assert got == [[0, 1, 4, 5, 6], [], 20, 30]


def test_morfeus_sterimol_pairs_stay_with_morfeus():
    got = _run(["pickedSterimolPairs"], """
      const state = { sterimol: [[1, 4]], mf_sterimol: [[2, 7]] };
      console.log(JSON.stringify(pickedSterimolPairs()));""")
    assert got == [[1, 4]]


def test_series_flags_wrong_picks_not_wobble():
    got = _run(["seriesOutliers", "seriesR"], """
      const fr = [1909.4, 1906.4, 1906.6, 1903.7, 1905.1, 1904.9, 1905.8, 1906.3, 1906.3, 1906.4];
      const dih = Array.from({ length: 40 }, (_, i) => (i === 7 ? 5 : 175));
      const q = [-0.30, -0.31, -0.29, -0.30, -0.32, -0.30, -0.05, -0.31, -0.30, -0.29];
      console.log(JSON.stringify([[...seriesOutliers(fr)], [...seriesOutliers(dih)], [...seriesOutliers(q)],
        seriesR([1, 2, null, 4], [2, 4, 9, 8]), seriesR([1, 2], [1, 2])]));""")
    assert got[:3] == [[], [7], [6]]          # a 3 cm-1 wobble is not flagged; a flipped dihedral and a wrong atom are
    assert got[3] == {"r": 1, "n": 3} and got[4] == {"r": None, "n": 2}


def test_conformer_icc_is_audit_icc1():
    """The strip's ICC is M3_modeler.audit.icc1 (unequal group sizes, missing values dropped)."""
    import sys
    sys.path.insert(0, str(PAGE.parents[1]))
    from M3_modeler.audit import icc1
    groups = [[1.0, 1.2, 0.9], [2.0, 2.4], [0.5, 0.7, 0.6, 0.4], [3.1]]
    v = [x for g in groups for x in g] + [float("nan")]
    g_of = [k for k, g in enumerate(groups) for _ in g] + [0]
    got = _run(["seriesICC"], "console.log(JSON.stringify([seriesICC(%s, %s, 4), seriesICC([1, 2, 3], [0, 1, 2], 3)]));"
               % (json.dumps(v).replace("NaN", "NaN"), json.dumps(g_of)))
    assert abs(got[0] - icc1(groups)) < 1e-12
    assert got[1] is None                     # no molecule with two conformers: no ICC (NaN prints as null)


def test_steric_map_on_the_cu_fixture():
    """Total = the %Vbur gate reference; heights = an independent numpy version of morfeus.plot_steric_map's rule;
    quadrants within 2 points of morfeus octant_analysis(z=[3], xz=[2]) (77.3, 43.2, 47.3, 75.2: its grid sits ~1.2 higher)."""
    src = PAGE.read_text(encoding="utf-8")
    vec = re.search(r"const V = \{[\s\S]*?\n\};", src).group(0)
    fe = PAGE.parent / "feature_explorer"
    got = _run(["stericMapData"], vec + r"""
      const Vb = require(%s), lines = require("fs").readFileSync(%s, "utf8").trim().split(/\r?\n/).slice(2);
      const el = lines.map(l => l.trim().split(/\s+/)[0]), X = lines.map(l => l.trim().split(/\s+/).slice(1, 4).map(Number));
      const d = stericMapData(el, X, 1, 3.5, [3], Vb, 72), f = [...d.z].filter(v => !Number.isNaN(v));
      console.log(JSON.stringify({ total: d.total, quad: d.quad, xAtom: d.xAtom, weak: d.weak, n: f.length,
        sum: f.reduce((a, b) => a + b, 0), weak2: stericMapData(el, X, 1, 3.5, [2, 3], Vb, 72).weak }));""" % (
        json.dumps(str(fe / "vbur.js")), json.dumps(str(fe / "fixtures" / "phos_1_CuCl.xyz"))))
    assert abs(got["total"] - 59.560214) < 1e-5
    assert got["n"] == 3601 and abs(got["sum"] - 4462.46) < 0.01
    assert got["xAtom"] == 1 and got["weak"] is False and got["weak2"] is True    # x toward Cl2; P-Cu-Cl is near linear
    assert all(abs(a - b) < 2 for a, b in zip(got["quad"], [77.3, 43.2, 47.3, 75.2]))


@pytest.mark.parametrize("page", [PAGE],
                         ids=["visual_extractor"])
def test_every_inline_script_parses(page, tmp_path):
    """One syntax error stops a page's whole script (a line slipped between try and catch once left it dead)."""
    if NODE is None:
        pytest.skip("node is not installed")
    src = page.read_text(encoding="utf-8")
    for k, m in enumerate(re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", src, re.S)):
        f = tmp_path / f"s{k}.js"
        f.write_text(m.group(1), encoding="utf-8")
        out = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, f"script {k} (line {src[:m.start(1)].count(chr(10)) + 1}): {out.stderr[-400:]}"
