"""NoSymm logs print only 'Input orientation:'; the reader must take that table."""
from M2_data_extractor.feather_extractor import gauss_first_split, process_gaussian_standard_orientation_text

D = "-" * 69
TABLE = f""" {D}
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 {D}
      1          6           0        0.000000    0.000000    0.000000
      2          8           0        1.200000    0.000000    0.000000
 {D}
"""
LOG = " #p M062X/Def2TZVP Opt NoSymm\n 3/5=44,74=-55,75=-5,140=1/1,2,3;\n                          Input orientation:\n" + TABLE + " Rotational constants\n"


def test_input_orientation_only():
    df = process_gaussian_standard_orientation_text(gauss_first_split(LOG)[2])
    assert list(df["atom"].dropna())[-2:] == ["C", "O"] and float(df["x"].iloc[-1]) == 1.2


