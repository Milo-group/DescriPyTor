"""CLI surface a first-time user actually types."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-m", "descripytor", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_descripytor_help_lists_visual():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "visual" in result.stdout


def test_visual_help():
    result = _run("visual", "--help")
    assert result.returncode == 0, result.stderr
    assert "--no-browser" in result.stdout


def test_help_functions_does_not_import_ipywidgets():
    """Extractor imports help_functions; ipywidgets is notebook-only."""
    import ast

    tree = ast.parse((ROOT / "utils" / "help_functions.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".", 1)[0] == "ipywidgets":
            raise AssertionError("utils.help_functions must not import ipywidgets at module level")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] == "ipywidgets":
                    raise AssertionError("utils.help_functions must not import ipywidgets at module level")


def test_feature_explorer_is_the_name_and_theta_still_works():
    assert "feature_explorer" in _run("--help").stdout
    assert _run("feature_explorer", "--help").returncode == 0
    assert _run("theta", "--help").returncode == 0




def test_visual_extractor_is_the_name_and_gui_is_gone():
    result = _run("--help")
    assert "visual_extractor" in result.stdout
    assert _run("visual_extractor", "--help").returncode == 0
    assert _run("gui").returncode != 0


# ── the three converters run without questions when given -f / -a ─────────────────────────────────────────────────────
FEATHERS = ROOT / "descripytor" / "examples" / "feather_example"
CUBES = ROOT / "Getting_started_with_examples" / "cube_example"


def _xyz_folder(tmp_path, n=3):
    """The first n bundled feathers written as .xyz files (numbering as in the feather: atom 1 first)."""
    from M2_data_extractor.data_extractor import Molecules
    from utils.help_functions import data_to_xyz
    folder = tmp_path / "xyz"
    folder.mkdir()
    for mol in Molecules(str(FEATHERS)).molecules[:n]:
        data_to_xyz(mol.xyz_df, str(folder / (mol.molecule_name + ".xyz")))
    return folder


def test_help_of_every_command_has_an_example():
    for cmd in ("extractor", "logs_to_feather", "sterimol", "cube", "model", "visual_extractor", "feature_explorer"):
        out = _run(cmd, "--help")
        assert out.returncode == 0, (cmd, out.stderr)
        assert "descripytor " + cmd in out.stdout.split("Example", 1)[-1], cmd


def test_extractor_folder_defaults_to_the_current_folder():
    assert "default: the current folder" in " ".join(_run("extractor", "--help").stdout.split())


def test_parse_atoms():
    import pytest
    from descripytor.cli import parse_atoms
    assert parse_atoms("1,2") == [1, 2]
    assert parse_atoms("1,2 3,4") == [[1, 2], [3, 4]]
    for bad in ("", "a,b", "0,2", "1,,2", "-1,2"):
        with pytest.raises(SystemExit):
            parse_atoms(bad)


def test_converters_give_a_one_line_error_for_a_bad_folder_or_atoms(tmp_path):
    for cmd in ("sterimol", "cube", "logs_to_feather"):
        out = _run(cmd, "-f", str(tmp_path / "nowhere"), *(() if cmd == "logs_to_feather" else ("-a", "1,2")))
        assert out.returncode != 0 and "is not a folder" in out.stderr and "Traceback" not in out.stderr, cmd
    out = _run("sterimol", "-f", str(tmp_path), "-a", "1,2")           # a folder with no .xyz
    assert out.returncode != 0 and "no .xyz files" in out.stderr and "Traceback" not in out.stderr
    (tmp_path / "a.xyz").write_text("1\n\nH 0 0 0\n")
    out = _run("sterimol", "-f", str(tmp_path), "-a", "1;2")
    assert out.returncode != 0 and "bad atoms" in out.stderr and "Traceback" not in out.stderr


def test_sterimol_without_questions(tmp_path):
    import pandas as pd
    import pytest
    pytest.importorskip("morfeus")                                     # a declared dependency; the CI installs it
    folder = _xyz_folder(tmp_path)
    out_csv = tmp_path / "ster.csv"
    out = _run("sterimol", "-f", str(folder), "-a", "1,2 3,4", "-r", "cpk", "-o", str(out_csv))
    assert out.returncode == 0, out.stderr
    df = pd.read_csv(out_csv, index_col=0)
    assert len(df) == 3 and "B1_1-2" in df.columns and "L_3-4" in df.columns
    assert df["B1_1-2"].between(1.0, 3.0).all()
    out = _run("sterimol", "-f", str(folder), "-a", "1,2")             # default name: xyz_sterimol.csv in the folder
    assert out.returncode == 0, out.stderr
    assert (folder / "xyz_sterimol.csv").is_file()


def test_cube_without_questions(tmp_path):
    import shutil
    import pandas as pd
    import pytest
    pytest.importorskip("morfeus")
    cubes = sorted(CUBES.glob("*.cube")) if CUBES.is_dir() else []
    if not cubes:
        pytest.skip("no bundled cube files")
    folder = tmp_path / "cubes"
    folder.mkdir()
    shutil.copy(cubes[0], folder / cubes[0].name)
    out_csv = tmp_path / "cube.csv"
    out = _run("cube", "-f", str(folder), "-a", "1,2", "-o", str(out_csv))
    assert out.returncode == 0, out.stderr
    df = pd.read_csv(out_csv, index_col=0)
    assert list(df.index) == [cubes[0].name] and "B1_[1, 2]" in df.columns


def test_logs_to_feather_passes_its_folders(tmp_path, monkeypatch):
    from descripytor import cli
    calls = []
    monkeypatch.setattr(cli, "_load_runtime_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(cli, "logs_to_feather", lambda *a: calls.append(a), raising=False)
    (tmp_path / "a.log").write_text("x")
    cli.run_logs_to_feather(type("A", (), {"folder": str(tmp_path), "output": None})())
    cli.run_logs_to_feather(type("A", (), {"folder": str(tmp_path), "output": str(tmp_path / "f")})())
    assert calls == [(str(tmp_path),), (str(tmp_path), str(tmp_path / "f"))]
