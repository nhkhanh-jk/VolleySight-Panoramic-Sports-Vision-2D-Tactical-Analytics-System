# VolleySight — Panoramic Sports Vision & 2D Spatial Tactical Analytics

**VolleySight** is an end-to-end Computer Vision system that reconstructs full-court `3840 × 768` volleyball panoramas from multi-tile arena cameras, detects players, referees, and small fast-moving balls (`~33×34 px`), separates teams and Liberos without manual team annotations, and projects player footpoints onto a `18m × 9m` 2D tactical radar with **Voronoi court coverage** and **defensive dead-zone analysis**.

![VolleySight Live Demo](artifacts/eval/volleysight_demo.gif)

*Demo clip: ByteTrack ids + per-track vote keep the Libero flag stable (flag flips `202 → 27`).*

![Annotated Panorama Prediction](artifacts/eval/demo_panorama_pred.jpg)
![2D Tactical Voronoi Radar](artifacts/eval/demo_radar_pred.jpg)

*Held-out test match, predictions from the selected model after seam merging and per-class thresholds. Blue / red = teams, yellow = Libero, orange = referees; the black-framed slot is a background-filled missing tile.*

---

## 1. Key Engineering Highlights

1. **Leakage-Free Video-Grouped Evaluation (`src/data_split.py`):**
   - Audits `1,051` horizontal tiles (`768 × 768`) across `11` matches (`309` timestamps, `4,784` unique boxes; finds and drops `406` duplicated label lines from an export bug).
   - Proves empirically that naive random image splitting leaks static arena backgrounds across `5.0s` intervals, inflating validation `mAP@50` by **`+4.9`** points (`0.890 → 0.939`) and `mAP@50-95` by **`+13.6`** points (`0.469 → 0.605`).
2. **Panoramic Canvas Reconstruction & Cross-Tile Seam Merging (`src/panorama.py`):**
   - Recovers missing unannotated outer tiles (`_0`, `_4`) via per-video **Temporal Median Background Modeling** (`3840 × 768`).
   - Fuses **66 boundary-split objects** across tile seams (`x ∈ {768, 1536, 2304, 3072}`) using 1D vertical IoU (`IoU_y >= 0.30, delta_x <= 12 px`), then applies per-class confidence thresholds tuned on the validation split. On the held-out test match, panoramic precision rises from **`87.8%` to `95.2%`**, false positives drop **`71 → 25` (`-65%`)**, and F1 goes **`0.912 → 0.940`** at a small recall cost (`0.950 → 0.928`).
3. **Small-Object (`Ball`) Detection (`src/detector.py`):**
   - Fine-tunes eight runs with Mosaic (`1.0`) and scale (`0.5`) augmentation (`YOLO11s` at `768 / 1024 / 1280`, `YOLO11m` at `1024`, plus 80-epoch and second-seed repeats) and selects one by Val `mAP@50`: `YOLO11s @ 1280` (`0.897` vs `0.890` at native `768`). A 2-seed check shows this overall gap is within seed noise, but the `Ball` AP gain of `1280` over `768` holds for every seed. (Copy-Paste was dropped: Ultralytics only applies it with segmentation masks, so on box-only labels it was a silent no-op.)
   - On the held-out test video: `Player` **`0.992`**, `Referee` `0.920`, `Ball` **`0.840`** AP@50 (`Ball` recall `0.756`), `0.917 mAP@50`. Versus the `768` baseline, `Ball` AP improves (`0.817 → 0.840`) and the final panorama F1 improves (`0.928 → 0.940`), but tile-level test `mAP@50` is lower (`0.927 → 0.917`, driven by `Referee` `0.977 → 0.920`).
4. **Annotation-Free Tactical Intelligence (`src/tactics.py`):**
   - Projects player ground-contact points (`foot_pano`) via 4-point planar **Homography** onto standard FIVB `18.0m × 9.0m` court coordinates.
   - Combines court-half geometry with **CIE-Lab torso K-Means clustering** to identify `TEAM_LEFT`, `TEAM_RIGHT`, and contrasting-jersey `Libero` players. There are no team labels to score accuracy against; as a sanity check, `35/36` test frames (`97.2%`) split into a plausible `4–7` players per side.
   - Computes `0.1m`-resolution (`180 × 90`) bounded **Voronoi tessellations** per half-court (`81.0 m²`), quantifying per-player controlled area (`m²`), team coverage `%`, and unprotected **Defensive Dead Zones** (`> 2.5m` from any defender).

---

## 2. Quantitative Results & Ablations

Full tables available in [`artifacts/eval/ablation_results.md`](artifacts/eval/ablation_results.md).

### 2.0 Model Selection (Group Val, 2 unseen matches)
| Run | Base | `imgsz` | Epochs | Seed | Precision | Recall | mAP@50 | mAP@50-95 | `Ball` AP@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `group_split` | YOLO11s | 768 | 40 | 0 | 0.888 | 0.865 | 0.890 | 0.469 | 0.719 |
| `group_s1024` | YOLO11s | 1024 | 40 | 0 | 0.883 | 0.827 | 0.884 | **0.488** | 0.712 |
| **`group_s1280` (selected)** | YOLO11s | 1280 | 40 | 0 | **0.900** | 0.892 | **0.897** | 0.468 | 0.751 |
| `group_m1024` | YOLO11m | 1024 | 40 | 0 | 0.827 | 0.835 | 0.867 | 0.452 | **0.754** |
| `group_s768_e80` | YOLO11s | 768 | 80 | 0 | 0.880 | **0.907** | 0.894 | 0.486 | 0.718 |
| `group_s768_e80_seed1` | YOLO11s | 768 | 80 | 1 | 0.795 | 0.838 | 0.853 | 0.462 | 0.635 |
| `group_s1280_e80` | YOLO11s | 1280 | 80 | 0 | 0.869 | 0.890 | 0.892 | 0.460 | 0.750 |
| `group_s1280_e80_seed1` | YOLO11s | 1280 | 80 | 1 | 0.822 | 0.852 | 0.867 | 0.459 | 0.673 |

What the extra runs show:
- **Seed noise dominates the overall metric.** Changing only the seed moves Val `mAP@50` by `0.041` at `768` (`0.853–0.894`) and `0.025` at `1280` (`0.867–0.892`), several times the `+0.007` gap that selected `1280`. With `728` training tiles, the overall `768` vs `1280` difference is not significant.
- **The `Ball` gain from `1280` is consistent.** For the same seed, `Ball` AP@50 is higher at `1280`: `0.718 → 0.750` (seed 0) and `0.635 → 0.673` (seed 1). This is the reason to keep the higher resolution, at `~2.8×` more pixels per tile.
- **Longer training does not help.** At 80 epochs the best Val epoch is `47–49` for seed 0, and Val `mAP@50` does not improve (`0.890 → 0.894` at `768`, `0.897 → 0.892` at `1280`). With `patience=15` the seed-1 `768` run stopped at epoch `38` (best epoch `13`).

The selection rule (highest Val `mAP@50`) is unchanged, so the selected model stays `group_s1280`.

### 2.1 Scene Leakage Benchmark (Random vs Video-Grouped Split)
| Train Split | Evaluation Set | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive Random Split | Random Val (leaked arenas) | 0.910 | 0.917 | 0.939 | 0.605 |
| **Video-Grouped Split (Ours)** | Group Val (2 unseen matches) | **0.888** | **0.865** | **0.890** | **0.469** |
| Naive Random Split | Group Test (`79/114` of its tiles were in random train) | 0.920 | 0.910 | 0.968 | 0.676 |
| **Video-Grouped Split (Ours)** | Group Test (unseen match) | **0.891** | **0.903** | **0.927** | **0.487** |

Both rows of a pair use the same recipe (`YOLO11s @ 768`); only the split differs. Random splitting inflates validation `mAP@50` by **`+4.9`** points and `mAP@50-95` by **`+13.6`** points. (The random split's own test set scores only `0.855 mAP@50` because it holds just `32` balls, so its `Ball` AP is too noisy to compare.)

### 2.2 Small-Ball Inference (selected `group_s1280`, Test Set)
| Inference | `Ball` AP@50 | `Ball` Recall | Overall mAP@50 |
| :--- | :---: | :---: | :---: |
| Standard (`imgsz=1280`) | **0.840** | **0.756** | 0.917 |
| High-Res Upscale (`imgsz=1920`) | 0.826 | 0.667 | **0.928** |
| TTA (`augment=True`) | 0.838 | 0.711 | 0.926 |

Once the model is trained at high resolution, extra test-time upscaling or TTA no longer helps the ball (for the `768` model, `1152 px` upscaling had raised `Ball` AP `0.817 → 0.863` but cut recall `0.756 → 0.644`). Standard inference is kept.

### 2.3 Cross-Tile Seam Fusion & Per-Class Confidence (panorama, `IoU >= 0.5`)
Every choice below was made on **Val**; Test is reported once. Ground truth is seam-merged only (occluded players are kept). Model: `group_s1280`. Per-class thresholds tuned on Val: `Player 0.45`, `Referee 0.30`, `Ball 0.45`.

| Split | Post-Processing | Precision | Recall | F1 | FP | FN | `Ball` F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Val | Raw per-tile predictions (conf 0.25) | 0.886 | 0.905 | 0.896 | 114 | 93 | 0.731 |
| Val | Seam merge (conf 0.25) | 0.927 | 0.890 | 0.908 | 69 | 108 | 0.731 |
| Val | Seam merge + global NMS (rejected) | 0.927 | 0.866 | 0.896 | 67 | 131 | 0.731 |
| Val | **Seam merge + per-class conf** | **0.947** | 0.888 | **0.916** | **49** | 110 | **0.747** |
| Test | Raw per-tile predictions (conf 0.25) | 0.878 | 0.950 | 0.912 | 71 | 27 | 0.766 |
| Test | Seam merge (conf 0.25) | 0.921 | 0.937 | 0.929 | 43 | 34 | 0.766 |
| Test | Seam merge + global NMS (not selected) | 0.933 | 0.928 | 0.930 | 36 | 39 | 0.774 |
| Test | **Seam merge + per-class conf** | **0.952** | 0.928 | **0.940** | **25** | 39 | **0.825** |

Global NMS was rejected because it lowers F1 on Val (it deletes real, mutually occluding players). A 768 px crop centred on each seam was also tried with the `768` model and rejected (Val F1 `0.910` < `0.914`). Gating seam merges on torso colour (CIE-Lab distance between the two halves) was also rejected: it lowered Val F1 at every threshold (`0.916 → ≤ 0.913`). The selected model and thresholds are written to `artifacts/eval/pipeline.json` and used by the dashboard and the demo video.

**Seam label audit.** No merged box joins two real players. Every merged `Player` box that matches no GT box on Val (`18/18`; Test `10/11`) is a person crossing the seam who is labelled in only one tile, so the correct full-person box costs 1 FP + 1 FN. Crops: [`artifacts/eval/seam_label_audit_val.jpg`](artifacts/eval/seam_label_audit_val.jpg).

---

## 3. Quickstart & Reproduction

```bash
# 0. Install dependencies (the dataset is not redistributed: place it in ./volleyball_data/)
pip install -r requirements.txt

# 1. Generate leakage-free video-grouped splits & dataset audit JSON
python3 src/data_split.py

# 2. Reconstruct per-video temporal median backgrounds & verify seam merging
python3 src/panorama.py

# 3. Select model + per-class thresholds on Val, regenerate ablation tables & pipeline.json
#    (needs a CUDA GPU for the 1024/1280 px candidates: run section B of colab/train_colab.ipynb)
python3 src/detector.py eval

# 4. Run 2D Homography, CIE-Lab Team/Libero clustering & Voronoi self-check
python3 src/tactics.py

# 5. Render README media with the selected model: demo mp4 + gif (ByteTrack, needs ./output.mp4),
#    annotated test panorama + radar
python3 src/tactics.py video

# 6. Run unit & integration test suite
python3 tests/test_pipeline.py

# 7. Launch interactive 3-panel Streamlit dashboard
streamlit run app.py
```

---

## 4. Repository Structure

```text
Volleyball/
├── volleyball_data/              # [local, read-only] 1,051 tiles (768x768) + YOLO labels + classes.txt
├── output.mp4                    # [local] broadcast clip used by the demo video and the dashboard
├── artifacts/
│   ├── splits/                   # [generated] symlinked group_split & random_split datasets
│   ├── backgrounds/              # [generated] temporal median background tiles per (video_id, tile_idx)
│   ├── runs/                     # [local] trained weights of the 9 runs (Colab), not in git
│   ├── homography.json           # Per-video 4-point court calibration -> 18m x 9m plane
│   └── eval/                     # Ablation tables, pipeline.json (selected model + thresholds), README media
├── src/
│   ├── data_split.py             # Dataset audit & video-grouped split generator
│   ├── panorama.py               # Temporal median background stitcher & cross-tile seam merger
│   ├── detector.py               # YOLO11 training, Val model/threshold selection & ablations
│   └── tactics.py                # CIE-Lab K-Means team/libero clustering, 2D homography & Voronoi
├── tests/
│   └── test_pipeline.py          # Automated verification suite (11/11 passing)
├── colab/
│   └── train_colab.ipynb         # Colab notebook: train candidates (A) + GPU eval (B)
├── app.py                        # Interactive Streamlit dashboard (Panorama + 2D Radar + JSON)
└── requirements.txt
```

---

## 5. Known Limitations

1. **Arena Overlap Across Video IDs:** While all `11` `video_id` prefixes are separated across Train/Val/Test, test video `mak0QV2pk` and train video `maJM7QoN7` were recorded in the same arena (`NetAachen`). True cross-venue evaluation is best reflected by the **Validation set (`0.897 mAP@50`)**, where `majXaA68z` and `maNen4zOD` come from completely distinct halls.
2. **Manual 4-Point Homography Calibration:** Court corners in `artifacts/homography.json` were calibrated manually on stitched background grids for the 9 full-court videos (`maoB9V01v` and `maOeB7zdz` are excluded from 2D projection due to having only 1–3 timestamps).
3. **One-Sided Seam Labels:** some players who cross a tile seam are annotated only in one tile. The seam merge then outputs the full person, which fails `IoU >= 0.5` against the half-person label and is scored as 1 FP + 1 FN. This, not wrong merges of two players at the net seam (`x = 1536`), explains the small recall drop after seam merging (Val `18/18` unmatched merged boxes; see §2.3). Labels are read-only, so scores are reported against them as-is.
4. **2D Ball Ground Projection:** Projecting an airborne ball through a ground-plane homography maps its perspective ray onto the floor rather than its true 3D `(X, Y, Z)` coordinates.
