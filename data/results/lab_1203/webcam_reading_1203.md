# Webcam tile reading, lab 12/03 images (T1.7 / T1.18, offline 12/04)

Script: `data/results/lab_1203/classify_1203.py` (full per-position tables: `classify_1203.txt`, `.json`).
Sensitivity: `sensitivity_1203.txt`. Pictures: `face_quads_1203.png`, `face_quads_1202.png` (crop boxes), `contact_sheet_1203.png`.
Templates: `vision/templates/webcam_1203/` (34; order checked on `contact_sheet.png`). The tables below used face_margin 0.06; the saved set was re-cut on 12/04 later at **0.14** with the `columns` geometry (`--session data/results/lab_1203/session_layout_163753_geo.json --a-order "87654321p 987654321m"`), see "Runtime reader" at the end.

## Method
- **Crop by geometry** (`vision/face_geometry.py`), not by the ivory blob: box centres = projective fit u(k) = (ak + b)/(ck + 1) to the 17 clicked points (click residual 0.4–5.7 px), v on a straight line; face width = pitch px × 24.73 / 35.8; face top and bottom = two straight lines measured in the row images (largest grey step, median over images, refit without positions > 3 px off). 12/03: height **108 → 101 px**, width **79 → 70 px** (pos 1 → 17); top line from 16/17 positions, bottom line from 15/17.
- Matching as before (`vision/classify.py`): colour, TM_CCOEFF_NORMED, scales 0.9 / 1.0 / 1.1, every template also turned 180°, face 60 × 80, face_margin 0.06; **shift search ±10 px** (config `border_px` 4 was for the blob box).
- One template per class (34).

## What the 12/03 images really show (checked by eye and by pixel difference)
- `labels_A.png` and `labels_A_flip.png` stand in the **row_17 order** (box 1 → 17: 8p … 1p 9m … 1m), not the tutorial order 1m … 8p. `labels_A` vs `row_17_retake`: mean difference 4–12 grey levels in the tile band (noise): the tiles were not moved. The record sheet says `labels_order_ok yes`.
- `row_17_armpose.png` shows the **labels_B order** (9p 1s … 9s E S W N C F P), several tiles still upside down (E S W N F), not the row_17 order.
- `row_17.png` (16:32) was taken before the webcam was moved; the clicked points belong to `row_17_retake.png`. Not used.
- No 排尺 in any 12/03 webcam image.

**So every 12/03 test is a same-position test:** each tile stands at the same box, same webcam place, as its template. Test (a) is close to a self-test (scores 0.97–0.999). The only test with tiles at other positions is across sessions (d).

## Results (face_margin 0.06, border 10; chosen before looking at the results)

| Test | Correct | Lowest margin of a correct read | Wrong / closest pairs |
|---|---|---|---|
| (a) `row_17_retake` (same positions as labels_A) | **17/17** | 0.129 (3m / 2m) | none; 2m/1m 0.160, 9m/6m 0.163 |
| (b) `labels_A_flip` (all 180°) | **17/17** | **0.009** (3m / 2m) | none; 2m/1m 0.112 |
| (b) `labels_B_flip` (all 180°) | **17/17** | 0.125 (4s / 5s) | none |
| (c) `row_17_armpose` (arm at photo pose, mixed up / down) | **17/17** | 0.096 (5s / 4s) | none |
| (d) 12/03 templates → 12/02 `row_17`, `labels_A`, `labels_B` | **50/51** | 0.027 (5p / 4p) | 8p → P (12/02 labels_A box 17; template from box 1) |
| (d) 12/02 templates → 12/03 retake, A_flip, B_flip, armpose | **65/68** | 0.007 (3m / 1m) | 8p → 6p twice (12/03 box 1; template from 12/02 box 17), 2m → 1m (box 16; template from box 2) |

(d): the 12/02 images have the 排尺 in front of positions 2–17, so (d) templates hold only the upper 85 % of the face and the queries the whole face (the template slides to the top, or turned 180° to the bottom). The 12/02 face height was not measurable (ruler) and was taken from the 12/03 height / width ratio per position. Control: 12/03 85 % templates on the 12/03 images: 68/68.

**Robustness of (b):** the saved template set (`webcam_1203`, geometry fitted on labels_A + labels_B only, 1–2 px different) reads `labels_A_flip` **16/17 (3m → 2m)**; the other three images stay 17/17. So (b) is 34/34 or 33/34 depending on a 1–2 px change of the crop: not a stable pass.

**Time per image** (laptop, 17 crops + 34 classes × 3 scales × 2 orientations): **0.51–0.59 s**, mean 0.58 s. In play only the draw position is read (1 tile): ≈ 0.03 s.

## Sensitivity (tuned on these same images: indicative only)
| face_margin | border | same-session a + b + c (/68), lowest margin | cross 03→02 (/51) | cross 02→03 (/68) |
|---|---|---|---|---|
| 0.06 | 10 | 68, 0.009 | 50 | 65 |
| 0.10 | 10 | 68, 0.044 | 51 | 66 |
| **0.14** | **10** | **68, 0.057** | **51** | **68** |
| 0.14 | 14 | 68, 0.056 | 51 | 67 |

With the saved geometry: margin 0.10 and 0.14 both give 17/17 on all four 12/03 images (lowest margin 0.026 / 0.052).

## Causes of the remaining errors
1. **Row ends (8p box 1 ↔ box 17):** the side face shows on the right at box 1 and on the left at box 17, and the tiles stand a few px off the box centre (box 1 tiles 8p / 9p touch the left edge of their template). A template from one end and a query from the other then disagree at the face edges; a wider inner margin (0.14) removes most of the edge.
2. **萬 tiles 1m / 2m / 3m:** they differ only by one or two short strokes in the top ≈ 25 % of the face; turned 180° the strokes are at the bottom. Margins 0.007–0.13.
3. **Only same-position images from 12/03:** labels_A was not re-ordered, so (a) does not test what it was meant to test.

## Next steps (proposal)
1. Runtime reader: `session_setup.py columns` builds the face geometry from the row image and stores it in the session file; `HandRowReader` reads with the geometric quad (blob kept for occupancy and offset); new config key for the read shift (10 px); `vision.hand_camera.templates_dir` = `vision/templates/webcam_1203`. Offline, no lab time.
2. face_margin 0.14 for the webcam (re-cut the templates), confirmed on images not used for tuning.
3. Next lab (≈ 5 min): one real cross-position image: the 17 labels_A tiles in the tutorial order (1m at box 1) **after** the row_17 image, checked on the screen before the photo; plus shuffled rows for ≥ 10 images per class (T1.6). Second template per class from the other row end if the ends still fail.

## Runtime reader (12/04, later; `runtime_reader_1203.py` / `.txt`)
Steps 1 and 2 done:
- **Reads.** `HandRowReader` reads only the geometric face. The geometry is stored by `session_setup.py columns` in `webcam.face_geometry`.
- **Webcam config.**
  - `vision.hand_camera.face_margin` = **0.14**. It was chosen on these same images, so it must be checked on the next lab images.
  - `vision.hand_camera.read_border_px` = **10**.
  - `vision.hand_camera.templates_dir` = `vision/templates/webcam_1203`, re-cut at 0.14.
- **Session file.** The geometry `columns` computes from `row_17_retake.png` is stored in `session_layout_163753_geo.json`, a copy of the lab file with the geometry added.

Results on the 12/03 images (real config; `vision.match.min_margin` set to 0 only for this check):

| Image | Standing | Read correctly | Lowest margin |
|---|---|---|---|
| row_17_retake | 17/17 | 17/17 | 0.080 (3m/2m) |
| labels_A_flip | 17/17 | 17/17 | 0.056 (3m/2m) |
| labels_B_flip | 17/17 | 17/17 | 0.148 (5s/4s) |
| row_17_armpose | **16/17** | 16/17 | 0.141 (5s/4s) |

**Total: 67/68 read, no wrong label.**
- **The one miss is occupancy, not reading.** Occupancy still uses the ivory blob. Box 1 at 18:36 is darker (median V 131, below `ivory_v_min` 140), so its blob breaks up.
- **Time:** 0.57–0.60 s for 17 reads, 0.039 s for one read including occupancy.

## Webcam min_margin (12/05; `min_margin_1203.py` / `.txt`)
**Set:** `vision.hand_camera.min_margin` = **0.05**. It is chosen on the 12/03 images (and the 12/02 images for the cross-session test), so it must be checked on the next lab images.

**Data:** all 187 reads, every position read:
- 68 same-session reads from the 12/03 checks;
- 119 reads from the cross-session test (d).

| Setting | Wrong reads | Margins of the wrong reads | Lowest correct margin |
|---|---|---|---|
| 0.14 / 10 (current config) | 0 | – | 0.009 in (d), 0.056 same-session |
| 0.06 / 10 | 4 | 0.039, 0.015, 0.013, 0.002 | – |
| 0.10 / 10 | 2 | 0.007, 0.001 | – |

| min_margin | Correct reads kept, current setting (of 187) | Wrong reads kept, all settings (of 6) |
|---|---|---|
| 0.04 | 185 | 0 |
| **0.05** | **184** (same-session 68/68) | **0** |
| 0.06 | 182 | 0 |
| 0.10 | 173 | 0 |

- **Why 0.05 and not 0.04.** 0.04 keeps one more correct read but sits only 0.001 above the largest wrong margin (0.039); 0.05 leaves 0.011 headroom.
- A rejected read costs another image. An accepted wrong read would make the robot act on the wrong tile.
