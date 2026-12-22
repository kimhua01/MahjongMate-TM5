"""Lab 12/02 offline: classify row_17 with the labels templates, then an occlusion test
(180 deg turn + the bottom band of the face covered by the ruler). Run from the repo root."""
import json, sys
import cv2, numpy as np
sys.path.insert(0, ".")
from common.config import Config
from mahjong.tiles import tile_name
from tools.make_webcam_templates import reader_for, ORDER
from vision.classify import TemplateClassifier
from vision.tile_reader import face_query, box_quad, load_templates

OUT = sys.argv[1]
cfg = Config.load("config/mahjongmate.json")
sess = json.load(open("data/lab_1202/session_layout_210807.json"))
reader = reader_for(cfg, sess)
FACE = cfg.get_vector("vision.match.face_size_px", 2); FW, FH = int(FACE[0]), int(FACE[1])
MARGIN = cfg.get("vision.match.face_margin", float); BORDER = cfg.get("vision.match.border_px", int)
clf = TemplateClassifier(BORDER, color=True, scales=cfg.get("vision.match.scales", list))
templates = load_templates("vision/templates/webcam_1202")
for lab, face in templates.items():
    clf.add(lab, face)

img = cv2.imread("data/lab_1202/webcam/row_17.png")
# ruler colour for the solid fill: median of the red band in front of position 9 (row_17)
RULER_BGR = np.median(img[925:940, 946:970].reshape(-1, 3), axis=0)
boxes = reader.read(img).boxes
truth = {k: ORDER["A"][17 - k] for k in range(1, 18)}      # row_17 = labels_A reversed

def match(q):
    sc = clf.scores(q)
    ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
    (b, (s, rot)), (r, (rs, _)) = ranked[0], ranked[1]
    return b, s, s - rs, r, rot

def cover_bottom(q, frac, mode):
    """cover the bottom `frac` of the TILE height (as the ruler does) in query q"""
    q = q.copy()
    tile_h = FH / (1 - 2 * MARGIN)                         # tile height in query px
    y_bottom = BORDER + FH + MARGIN * tile_h               # tile bottom edge in query px
    y0 = int(round(y_bottom - frac * tile_h))
    band = q[y0:]
    if mode == "solid":
        band[:] = RULER_BGR
    else:                                                  # seen through red acrylic
        v = band.max(axis=2).astype(np.float32)
        band[:] = np.stack([0.15 * v, 0.2 * v, v], axis=2).astype(np.uint8)
    return q

res = {"row_17": [], "occlusion": {}}
print("row_17 (labels_A reversed; pos 9 = 9m is at the same position as in labels_A)")
print("pos truth  read  score  margin  runner-up  rot")
ok = 0
queries = {}
for k in range(1, 18):
    q = face_query(img, box_quad(*boxes[k]), FACE, MARGIN, BORDER)
    queries[k] = q
    b, s, m, r, rot = match(q)
    ok += b == truth[k]
    res["row_17"].append(dict(pos=k, truth=tile_name(truth[k]), read=tile_name(b), score=round(s, 3),
                              margin=round(m, 3), runner_up=tile_name(r), rotated=rot))
    print("%3d  %-4s  %-4s  %.3f  %.3f   %-4s      %s" % (k, tile_name(truth[k]), tile_name(b), s, m,
                                                           tile_name(r), rot))
print("correct %d / 17, min margin %.3f" % (ok, min(d["margin"] for d in res["row_17"])))

def occl_run(name, items, fracs=(0.09, 0.14, 0.20), modes=("tint", "solid")):
    out = {}
    for mode in modes:
        for f in fracs:
            wrong, rows = [], []
            for key, lab, q in items:
                qr = cv2.rotate(q, cv2.ROTATE_180)          # the tile stands upside down
                qc = cover_bottom(qr, f, mode)
                b, s, m, r, rot = match(qc)
                rows.append(dict(item=key, truth=tile_name(lab), read=tile_name(b), score=round(s, 3),
                                 margin=round(m, 3), runner_up=tile_name(r)))
                if b != lab:
                    wrong.append("%s->%s" % (tile_name(lab), tile_name(b)))
            low = sorted(rows, key=lambda d: d["margin"])[:4]
            print("  %-5s band %2d %%: correct %2d/%d  wrong %s  lowest margins %s" % (
                mode, round(100 * f), len(items) - len(wrong), len(items), wrong or "none",
                ", ".join("%s %.3f (%s)" % (d["truth"], d["margin"] if d["truth"] == d["read"] else -1,
                                            d["runner_up"]) for d in low)))
            out["%s_%d" % (mode, round(100 * f))] = dict(wrong=wrong, rows=rows)
    return out

print("\nOcclusion test A: row_17 crops (fair: other positions than the templates, except 9m)")
res["occlusion"]["row_17"] = occl_run("row_17", [(k, truth[k], queries[k]) for k in range(1, 18)])
print("\nOcclusion test B: the 34 templates themselves as queries (self-test, optimistic)")
items = []
for lab, face in sorted(templates.items()):
    q = cv2.copyMakeBorder(cv2.resize(face, (FW, FH)), BORDER, BORDER, BORDER, BORDER, cv2.BORDER_REPLICATE)
    items.append((tile_name(lab), lab, q))
res["occlusion"]["templates"] = occl_run("templates", items)
json.dump(res, open(OUT + "/classify_1202.json", "w"), indent=1, ensure_ascii=False)

# picture of the covered queries for 1m..9m (tint, 14 %)
pics = [cv2.resize(cover_bottom(cv2.rotate(queries[k], cv2.ROTATE_180), 0.14, "tint"), None, fx=2, fy=2,
                   interpolation=cv2.INTER_NEAREST) for k in range(17, 8, -1)]
cv2.imwrite(OUT + "/occl_1m_9m_tint14.png", np.hstack(pics))
