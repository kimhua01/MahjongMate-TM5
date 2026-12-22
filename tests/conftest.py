"""Shared test setup: the attention signal (app/attention.py) rings no terminal bell in tests and
never stays installed between tests."""
import os

import pytest

from app import attention


@pytest.fixture(autouse=True)
def _quiet_attention(monkeypatch):
    monkeypatch.setattr(attention.Sound, "_bell", lambda self: None)
    yield
    attention.install(None)


@pytest.fixture
def before_accuracy_test(tmp_path, monkeypatch):
    """The state before the 12/15 accuracy test: the 12/07 calibration, no accuracy file. (Since
    12/15 22:14 config/ holds the lab's corrected calibration and its passed accuracy test.)"""
    from app import row_camera as rcm
    real = rcm._path

    def path(p):
        if os.path.basename(p) == "top_calib.json":
            return real("config/top_calib_1207_single.json")
        if os.path.basename(p) == "top_accuracy.json":
            return str(tmp_path / "no_accuracy_yet.json")
        return real(p)
    monkeypatch.setattr(rcm, "_path", path)
