"""vision/face_geometry.py: geometric front-face crop of the hand row (12/04)."""
import cv2
import numpy as np
import pytest

from tests import synth
from vision import face_geometry as fg


def perspective_row(click_noise=0.0, seed=0):
    """Row seen at an angle like the 12/03 webcam: 17 faces whose size shrinks along the
    row (depth grows linearly), ivory faces with a dark symbol, dark background above,
    white guide paper below the faces. Returns image, clicked points, true quads."""
    rng = np.random.default_rng(seed)
    img = np.full((1080, 1920, 3), (40, 36, 34), np.uint8)
    k = np.arange(17, dtype=np.float64)
    depth = 1.0 + 0.012 * k                              # relative distance to the camera
    u = 960 + (k - 8) * 110.0 / depth / 1.05             # pinhole: x ~ X / Z
    v = 880 - 3.0 * k
    h = 108.0 / depth
    w = 0.73 * h
    quads = []
    for i in range(17):
        q = [[u[i] - w[i] / 2, v[i] - h[i] / 2], [u[i] + w[i] / 2, v[i] - h[i] / 2],
             [u[i] + w[i] / 2, v[i] + h[i] / 2], [u[i] - w[i] / 2, v[i] + h[i] / 2]]
        quads.append(q)
        # paper strip under the face, a dark shadow line between face and paper
        cv2.rectangle(img, (int(u[i] - 60), int(v[i] + h[i] / 2) + 2),
                      (int(u[i] + 60), int(v[i] + h[i] / 2) + 40), (250, 250, 250), -1)
        synth.paste(img, q, i)
        cv2.line(img, (int(u[i] - w[i] / 2), int(v[i] + h[i] / 2) + 1),
                 (int(u[i] + w[i] / 2), int(v[i] + h[i] / 2) + 1), (90, 90, 90), 1)
    clicks = np.stack([u, v], axis=1) + rng.normal(0, click_noise, (17, 2))
    return img, clicks.tolist(), quads, h


def test_fit_u_recovers_a_projective_row_from_noisy_clicks():
    k = np.arange(17)
    true = (95.0 * k + 40.0) / (0.01 * k + 1.0)
    noisy = true + np.random.default_rng(1).normal(0, 4.0, 17)
    fit = fg.fit_u(noisy)
    assert np.abs(fit - true).max() < 4.0
    assert np.abs(fit - true).mean() < np.abs(noisy - true).mean()


def test_robust_line_drops_outliers():
    x = np.arange(17) * 100.0
    y = 800 - 0.03 * x
    y[0] -= 15.0                           # e.g. the top of a background object
    y[9] += 12.0
    a, b, keep = fg.robust_line(x, y, 3.0)
    assert a == pytest.approx(800, abs=0.01) and b == pytest.approx(-0.03, abs=1e-5)
    assert 0 not in keep and 9 not in keep and len(keep) == 15


def test_robust_line_refuses_too_few_agreeing_points():
    with pytest.raises(fg.GeometryError):
        fg.robust_line(np.arange(17.0), np.random.default_rng(2).normal(0, 50, 17), 1.0)


def test_build_finds_face_edges_and_linear_height():
    img, clicks, quads, h = perspective_row(click_noise=3.0)
    geo = fg.build([img], clicks, synth.TILE_W, synth.PITCH_MM, tol_px=3.0)
    for k in (0, 8, 16):
        got = np.array(geo.quad(k))
        true = np.array(quads[k])
        # top / bottom edge at the tile centre within 5 px (about 5 % of the face height;
        # the read searches +-10 px). The synthetic edges are level per tile and slightly
        # curved over the row (depth model), the fit is one straight line.
        assert abs(got[:2, 1].mean() - true[:2, 1].mean()) < 5.0
        assert abs(got[2:, 1].mean() - true[2:, 1].mean()) < 5.0
        assert abs(got[:, 0].mean() - true[:, 0].mean()) < 3.0      # centre column
    hs = [geo.height(k) for k in range(17)]
    assert hs[0] > hs[16]                                           # shrinks along the row
    assert abs(hs[0] - h[0]) < 5.0 and abs(hs[16] - h[16]) < 5.0
    again = fg.FaceGeometry.from_dict(geo.as_dict())
    assert np.allclose(again.quad(5), geo.quad(5), atol=0.05)


def test_build_with_a_given_height_line_ignores_hidden_bottoms():
    img, clicks, quads, h = perspective_row()
    img[int(min(q[2][1] for q in quads)) - 8:, :] = (40, 40, 200)    # red ruler in front
    u = [c[0] for c in clicks]
    hb, ha = np.polyfit(u, h, 1)
    geo = fg.build([img], clicks, synth.TILE_W, synth.PITCH_MM, bottom_from=(ha, hb))
    assert abs(geo.height(0) - h[0]) < 3.0 and abs(geo.height(16) - h[16]) < 3.0
    assert geo.info["bottom_used"] == "height line given"


def test_build_refuses_wrong_inputs():
    img, clicks, _, _ = perspective_row()
    with pytest.raises(fg.GeometryError):
        fg.build([img], clicks[:16], synth.TILE_W, synth.PITCH_MM)
    with pytest.raises(fg.GeometryError):
        fg.build([], clicks, synth.TILE_W, synth.PITCH_MM)
    with pytest.raises(fg.GeometryError):
        fg.build([img, img[:500]], clicks, synth.TILE_W, synth.PITCH_MM)
