"""Dipole frames take 1-based atoms on every selector, whatever program wrote the file."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FEATHER = ROOT / "descripytor" / "examples" / "feather_example" / "basic.feather"
FRAMES = ([1, 2, 3], [2, 1, 3], [3, 2, 1], [[1, 2], 3, 4], [[1, 2, 3], [4, 5], [6]])


def _orca_text(atoms, xyz, dipole_debye):
    from M2_data_extractor.orca_reader import AU_TO_DEBYE

    coords = "\n".join(f"  {a}  {x:14.8f}  {y:14.8f}  {z:14.8f}" for a, (x, y, z) in zip(atoms, xyz))
    dx, dy, dz = np.asarray(dipole_debye) / AU_TO_DEBYE
    return ("                                 * O   R   C   A *\n---------------------------------\n"
            "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n" + coords + "\n\n"
            f"FINAL SINGLE POINT ENERGY       -100.0\n"
            f"Total Dipole Moment    :  {dx:.12f}  {dy:.12f}  {dz:.12f}\n")


def _by_hand(xyz, mu, frame):
    """The documented frame, written out: y toward the axis atoms, x the in-plane part of the plane atoms, z = x cross y."""
    cen = lambda s: xyz[np.atleast_1d(s) - 1].mean(axis=0)
    o = cen(frame[0])
    y = cen(frame[1]) - o
    y /= np.linalg.norm(y)
    p = cen(frame[2]) - o
    x = p - (p @ y) * y
    x /= np.linalg.norm(x)
    return np.array([x, y, np.cross(x, y)]) @ mu


@pytest.fixture(scope="module")
def gaussian_and_orca(tmp_path_factory):
    from M2_data_extractor.data_extractor import Molecule

    g = Molecule(str(FEATHER))
    mu = g.gauss_dipole_df.iloc[0, :3].to_numpy(float)
    out = tmp_path_factory.mktemp("orca") / "basic.out"
    out.write_text(_orca_text(g.xyz_df["atom"], g.coordinates_array, mu))
    o = Molecule(str(out))
    assert o.xyz_df["atom"].tolist() == g.xyz_df["atom"].tolist()
    return g, o, mu


@pytest.mark.parametrize("frame", FRAMES)
def test_gaussian_and_orca_give_the_same_components_for_the_same_1_based_atoms(gaussian_and_orca, frame):
    g, o, mu = gaussian_and_orca
    dg = g.get_dipole_gaussian_df(frame).iloc[0, :3].to_numpy(float)
    do = o.get_dipole_gaussian_df(frame).iloc[0, :3].to_numpy(float)
    np.testing.assert_allclose(do, dg, atol=1e-5)          # ORCA prints 12 decimals in a.u.
    np.testing.assert_allclose(dg, _by_hand(np.asarray(g.coordinates_array, float), mu, frame), atol=1e-9)


@pytest.mark.parametrize("frame", ([0, 1, 2], [[0, 1], 2, 3], [1, 2, 0], [1, 2, 10_000]))
def test_atom_zero_or_past_the_end_is_refused_not_guessed(gaussian_and_orca, frame):
    """Before the fix [0, 1, 2] was read as origin 0, y-atom 0, plane-atom 1: a silent degenerate frame."""
    from M2_data_extractor.extractor_utils.dipole_utils import calc_dipole_gaussian

    g, o, mu = gaussian_and_orca
    for m in (g, o):
        with pytest.raises(ValueError, match="1-based"):
            calc_dipole_gaussian(m.coordinates_array, mu, frame)
    with pytest.raises(ValueError, match="1-based"):
        calc_dipole_gaussian(g.coordinates_array, mu, [1, 2, 3], center_atoms=[0, 1])
