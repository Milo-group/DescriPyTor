"""ORCA run with the external NBO interface writes NBO's own "Summary of Natural Population Analysis" block
into the .out, so NBO charges ARE available from ORCA - the reader's docstring used to say they were not, and
the descriptor was offered for Gaussian only. These tests pin the row format (the Natural Charge is the third
field, after element and index) and the two guards that keep a truncated block from becoming silent data loss."""
import pytest

from M2_data_extractor.orca_reader import _nbo, read_orca

# the block as NBO7 writes it: a titles line that contains dashes AND text, then the all-dashes rule
NBO_BLOCK = """ Summary of Natural Population Analysis:

                                                     Natural Population
             Natural    ---------------------------------------------
  Atom No    Charge        Core      Valence    Rydberg      Total
 ------------------------------------------------------------------
    C  1    0.68988      1.99999     3.27640    0.03372     5.31012
    N  2   -0.72033      1.99995     5.68908    0.03130     7.72033
    O  3   -0.61547      1.99998     6.58430    0.03119     8.61547
    H  4    0.43210      0.00000     0.56600    0.00190     0.56790
 ======================================================================
"""
EXPECTED = [0.68988, -0.72033, -0.61547, 0.43210]


def test_reads_the_natural_charge_column_in_order():
    assert _nbo(NBO_BLOCK.splitlines(), 4) == pytest.approx(EXPECTED)


def test_titles_line_with_dashes_is_not_mistaken_for_the_rule():
    """The "Natural ------" titles line is all dashes except the word; taking it as the rule would offset every row."""
    q = _nbo(NBO_BLOCK.splitlines(), 1)
    assert q == pytest.approx([EXPECTED[0]])


def test_no_block_gives_none():
    assert _nbo(["ORCA was run without the NBO keyword", "MULLIKEN ATOMIC CHARGES"], 4) is None


def test_truncated_block_gives_none_not_a_short_list():
    """A killed job can leave the table half-written; a partial list would silently mis-assign every charge."""
    cut = NBO_BLOCK.splitlines()[:-3]                      # two rows short of the four atoms
    assert _nbo(cut, 4) is None


def test_block_shorter_than_the_molecule_gives_none():
    assert _nbo(NBO_BLOCK.splitlines(), 5) is None         # 5 atoms asked, 4 rows plus the "=====" terminator


MIN_OUT = """                                 * O   R   C   A *

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C      0.000000    0.000000    0.000000
  N      1.350000    0.000000    0.000000
  O     -0.600000    1.100000    0.000000
  H      1.900000    0.850000    0.000000

FINAL SINGLE POINT ENERGY      -245.123456789

""" + NBO_BLOCK


def test_read_orca_exposes_the_charges_under_nbo(tmp_path):
    f = tmp_path / "job.out"
    f.write_text(MIN_OUT, encoding="utf-8")
    charges = read_orca(str(f))["charges"]
    assert charges["nbo"] == pytest.approx(EXPECTED)
    assert "cm5" not in charges                            # CM5 is Gaussian's; ORCA prints none


def test_read_orca_omits_nbo_when_the_run_had_none(tmp_path):
    f = tmp_path / "plain.out"
    f.write_text(MIN_OUT.replace("Summary of Natural Population Analysis:", "Summary of nothing:"), encoding="utf-8")
    assert "nbo" not in read_orca(str(f))["charges"]
