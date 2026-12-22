"""12/01: a fake data/lab_MMDD/ laid out exactly as the lab procedure says; both
Wednesday-night tools run on it with --lab only."""
import json
import os

import pytest

from tests import fake_lab
from tools import lab_files as lf
from tools import make_webcam_templates as mwt
from tools import partc_feasibility as pf


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    return fake_lab.build(str(tmp_path_factory.mktemp("data")))


def test_lab_files_find_what_the_lab_tools_saved(lab):
    assert lf.newest_session(lab).endswith("session_layout_103000.json")
    assert lf.newest_session(lab, need_webcam=True).endswith("session_layout_103000.json")
    assert pf.tcp_z_from_report(lab) == pytest.approx(fake_lab.TCP_Z)
    assert lf.report_value(lab, "row_top_all17") == "yes"
    with pytest.raises(lf.LabFileError):
        lf.camera(lab, "row_top_missing")


def test_templates_from_the_lab_folder(lab, tmp_path, capsys):
    out = tmp_path / "webcam_1202"
    assert mwt.main(["--lab", lab, "--out", str(out)]) == 0
    assert len([f for f in os.listdir(out) if f[:2].isdigit()]) == 34
    assert (out / "contact_sheet.png").exists()


def test_templates_refuse_a_day_without_columns(lab, tmp_path, capsys):
    os.rename(os.path.join(lab, "session_layout_103000.json"), str(tmp_path / "moved.json"))
    try:
        assert mwt.main(["--lab", lab, "--out", str(tmp_path / "t")]) == 1
        assert "columns" in capsys.readouterr().err
    finally:
        os.rename(str(tmp_path / "moved.json"), os.path.join(lab, "session_layout_103000.json"))


def test_partc_from_the_lab_folder(lab, capsys):
    assert pf.main(["--lab", lab]) == 0
    out = capsys.readouterr().out
    assert "row_top_gaps: empty [4, 9, 15] (expected [4, 9, 15]): OK" in out
    assert "offset = Zc_est - (TCP Z - table Z)" in out
    folder = [d for d in os.listdir(lab) if d.startswith("partc_")]
    assert len(folder) == 1
    res = json.load(open(os.path.join(lab, folder[0], "result.json"), encoding="utf-8"))
    assert res["tcp_z"] == pytest.approx(fake_lab.TCP_Z)
    sd = res["estimate"]["zc_sd_mm"]
    assert res["camera_offset_mm"] == pytest.approx(fake_lab.CAMERA_OFFSET_MM, abs=max(3 * sd, 15))
    assert set(range(6, 13)) <= set(res["usable"])
