# Changelog

## 0.5.6

- **The visual extractor's 3D view is resizable and tidier.** It fills the window and can be dragged to any size (bottom edge: height; edge between the
  columns: width; double-click for the default); the size is kept and the figure refits. The controls are grouped: Show (feature chips with their menus),
  the three panels under the figure on one row, and one toolbar with Load..., View... (Names, Values, Aa, index labels, H, rings, Clean view), Measure,
  Recenter, Screenshot, Explorer and ?. No control was removed; the keys are unchanged.
- **Paste XYZ is checked** before it replaces the molecule: a bad block is named and the molecule stays (it used to leave an empty view and a console
  error). A block without the atom-count line is accepted. "1 steps" reads "1 step", and `/favicon.ico` no longer logs a 404.

## 0.5.5 — 2026-12-01

- **Dipole frames take 1-based atom numbers on every selector** (`dipole_utils.atoms_to_zero_based`). The old code
  guessed the numbering per selector, so `[0, 1, 2]` was read as origin 0, y-atom 0, plane-atom 1 and gave a degenerate
  frame without a warning. **Breaking:** atom 0, a negative number or one past the last atom now raises `ValueError`.
  1-based calls give the same values as before. ORCA prints 0-based atom labels: add 1 before passing them.
- **Gaussian NoSymm logs are read.** They print only "Input orientation:", and the reader looked for a Standard
  orientation block that was not there. Converting a folder of logs no longer stops at the first unreadable one.
- **How decided the B5 atom is:** `calc_sterimol(..., margins=True)` adds `B5_margin` (the winner's B5 minus the best
  other atom's), `locB5_runnerup` and `loc_B5_tieavg` (loc_B5 averaged over near-ties). A small margin with a far-off
  runner-up means loc_B5 can jump between conformers. Off by default, so tables keep their columns.
- **%V_bur in a frame fixed by the complex:** `metal_complex.VBUR_FRAME = "donors"` turns the %V_bur grid with the
  metal and its two donors, so the value no longer moves when the file is rotated. The default stays `"lab"`.
- **Visual extractor:** Load picks and Save picks read and write the picks as a .json file (`picks.json`). The Extract
  section's button is now **Save run config**: it writes `run_config.json`, the input of `descripytor extractor -i`.
  The page is called the visual extractor everywhere (it was the 3D atom picker, and Visual Workflow in its header).
  A file without an energy no longer shows `E = 0.000000` in the molecule header. The text for `basic.feather` says what it
  is: the parent (X = H) of the bundled set of 10 substituted benzenes.
- **Command line:** `descripytor logs_to_feather -f LOG_FOLDER [-o OUT_FOLDER]`, `descripytor sterimol -f XYZ_FOLDER -a "1,2 3,4"
  [-r CPK|bondi] [-o OUT.csv]` and `descripytor cube -f CUBE_FOLDER -a "1,2 3,4" [-o OUT.csv]` run without questions; without
  the options they ask as before. A bad folder or atom string stops with a one-line message. Every command's `--help` has an
  example, and `extractor -f` says it defaults to the current folder.
- **Docs:** the vibration windows in WORKFLOW 6.1 match the code (stretch 1400–4000, bend 1300–1800, `Upper bend`); θ is
  defined as the angle between the vector to the B5 atom and the plane through the Sterimol axis parallel to the B1 face;
  Python 3.9–3.11 with tests on 3.11; the README shows the input JSON and what `extractor -o` and `model` write and ask.
- `M2_data_extractor.extractor_utils.sterimol_utils` imports on its own; before, it needed `data_extractor` imported first
  ("No module named 'bond_graph'").

## 0.5.4 — 2026-11-10

- **Sterimol kept every atom again with an empty drop list.** `drop_atoms=[]` (what the feature-set path passes)
  detached the molecule's last atom, so L and B5 lost a substituent whenever it was numbered last. Atom numbers outside
  the molecule are now refused with a message.
- **Vibration windows.** Bends stop at 1800 cm⁻¹ (above that, two H on one centre returned the C–H stretch), and
  stretches reach 4000 cm⁻¹ (unscaled N–H and O–H stretches were cut off and a C=O was returned instead).
- **NBO charges from ORCA** outputs run with the NBO interface (`nbo_atom_*`).
- **Buried volume and the exact cone angle** are main features (`vbur_<atom>_r<R>`, `cone_angle_<atom>`); the cone
  angle needs no morfeus (`extractor_utils/cone_angle.py`).
- **Visual extractor:** an Across the folder strip (one row per feature, one dot per molecule), a steric map, a
  two-molecule compare, conformer swing, feature toggles under the 3D view and a right-click menu.
- **Linear regression is back** (`M3_modeler`): an exhaustive search of ordinary least-squares models over a feature
  table, ranked by leave-one-out Q², with a report per model (fit, folds, VIF, coefficients, left-out samples).
  `descripytor model -m regression`, `M3_modeler.modeling.LinearRegressionModel`, and
  `Getting_started_with_examples/Practical_Notebook_Modeling.ipynb` with its example table.
- `shap` is optional: without it the report skips its SHAP page.

## 0.5.3 — 2026-11-03

- **The arm's stereocentre is read at the carbon next to the donor** (`metal_complex.STEREOCENTRE_RULE = "alpha_carbon"`).
  The previous rule took the largest substituent anywhere on the donor's ring, so a 5,5-diphenyl oxazoline was read
  through a phenyl about 5 Å from the metal. R is now the group on that carbon with the larger B1. `"alpha"` restores the
  previous pick.
- **The metal bonds only its co-ligands and two donors** (`metal_complex.METAL_BONDS = "donors"`). The covalent rule also
  bonded it to nearby carbons (an imine carbon at 2.70 Å), aryl chlorides and a third donor, and each such edge cut the arm
  fragments. A mer tridentate is now read at its outer two donors, with a warning. `"all"` restores the previous graph.
- Arm values change for metal complexes with such a contact or such a substituent.

## 0.5.2 — 2026-11-01

- Built-in structures renamed; the example run script and the mode viewer removed (ORCA reading stays, in `utils/orca_text.py`).

## 0.5.1 — 2026-11-01

- Package description and documentation wording.

## 0.5.0 — 2026-10-31

DescriPyTor is now a descriptor-extraction package. It reads Gaussian, ORCA, xTB and `.xyz` output and returns a
feature table defined atom by atom. Earlier releases are withdrawn.

- **Descriptors:** Sterimol (L, B1, B5, loc_B1, loc_B5, θ and the in-plane azimuth, from tabulated radii or a density
  cube), charges and charge differences, the dipole in a frame you define, bond lengths, angles and dihedrals,
  stretching, bending and ring vibrations, buried volume and cone angle, and metal-complex descriptors.
- **Pages:** the visual extractor (`descripytor visual_extractor`) picks atoms on the molecule and extracts the table
  for a folder; the feature explorer (`descripytor feature_explorer`) draws every descriptor on the molecule.
- **Command line:** `extractor`, `logs_to_feather`, `sterimol`, `cube`, and `pipeline` (SMILES to structures and
  chained cluster stages).
- Bonds follow covalent radii (Pyykkö, × 1.15) with a separate metal rule; the B1 scan runs every degree.
