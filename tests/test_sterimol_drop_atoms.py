"""Sterimol's drop_atoms renumbering.

Until 9 Nov 2026 any drop_atoms that was not None -- including the [] the visual extractor always sends -- built its
old->new map 0-based while atoms and bonds are 1-based, so every bond to a molecule's last atom was lost (a para
substituent stored last vanished from L), and a real drop left the axis atoms pointing at the wrong atoms.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from M2_data_extractor.data_extractor import Molecule  # noqa: E402

NITRO = ROOT / "Getting_started_with_examples" / "feather_example" / "p_nitro.feather"
AXIS = [14, 17]          # ring C -> nitro N; the nitro O31 is the molecule's last atom


def _sterimol(drop):
    with contextlib.redirect_stdout(io.StringIO()):
        m = Molecule(str(NITRO))
        return m.get_sterimol(AXIS, drop_atoms=drop)[["B1", "B5", "L"]].round(4).values.tolist()


def test_an_empty_drop_list_keeps_the_last_atom():
    assert _sterimol([]) == _sterimol(None)


def test_dropping_an_atom_outside_the_fragment_changes_nothing():
    """H5 and H6 sit on the other ring, below both axis atoms, so dropping either renumbers the axis."""
    ref = _sterimol(None)
    assert _sterimol([5]) == ref and _sterimol([5, 6]) == ref
