"""casmsocial loads the .env of the folder a run starts in."""

import os
from pathlib import Path

import dotenv.main
import pytest

import casmsocial.casmpop as casmpop
from casmsocial.casmpop import CasmPop
from casmsocial.run_dotenv import load_run_dotenv

KEY = "CASMSOCIAL_TEST_RUN_DOTENV"


@pytest.fixture(autouse=True)
def restore_environment(monkeypatch):
    """Undo every variable a loaded .env sets."""
    saved = dict(os.environ)
    monkeypatch.delenv(KEY, raising=False)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_finds_env_file_above_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"{KEY}=model-repo\n")
    subfolder = tmp_path / "scripts"
    subfolder.mkdir()
    monkeypatch.chdir(subfolder)

    assert load_run_dotenv()
    assert os.environ[KEY] == "model-repo"


def test_shell_variables_win_over_the_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"{KEY}=file\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(KEY, "shell")

    load_run_dotenv()

    assert os.environ[KEY] == "shell"


def test_no_env_file_does_not_fall_back_to_another_folder(monkeypatch):
    loaded = []
    monkeypatch.setattr(dotenv, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: loaded.append(args))

    assert not load_run_dotenv()
    assert loaded == []


def test_model_reads_data_paths_from_the_run_folder(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        f'CASMSOCIAL_DATA_PATH="{tmp_path}"\nCASMSOCIAL_DUCKLAKE_PATH="{tmp_path / "lake"}"\n'
    )
    monkeypatch.chdir(tmp_path)
    for name in ("CASMSOCIAL_DATA_PATH", "CASMSOCIAL_DUCKLAKE_PATH", "CASMSOCIAL_DUCKLAKE_URI"):
        monkeypatch.delenv(name, raising=False)
    opened = []
    monkeypatch.setattr(casmpop, "get_ducklake_connection", lambda path, **kwargs: opened.append(path))
    model = CasmPop.__new__(CasmPop)

    model._set_data_resources()

    assert model.data_path == Path(tmp_path)
    assert opened == [tmp_path / "lake"]
