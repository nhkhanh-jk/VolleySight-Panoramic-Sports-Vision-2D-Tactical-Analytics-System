"""Phase 2 - Train YOLO, chon model + nguong tren Val, danh gia va ablation.

python3 src/detector.py train                    # baseline: group_split (model chinh) + random_split (chung minh leak)
python3 src/detector.py train group_s1024 ...    # train them ung vien trong RECIPES (Colab GPU)
python3 src/detector.py eval                     # chon model + nguong tren Val -> ablation_results.md + pipeline.json
"""
import json
import sys
from collections import defaultdict
from functools import cache

import numpy as np

from data_split import CLASSES, DATA, OUT, parse_name
from panorama import TILE, gt_boxes_global, merge_seam_boxes

RUNS = OUT / "runs"
SPLITS = OUT / "splits"
PIPELINE = OUT / "eval" / "pipeline.json"   # cau hinh suy luan da chon tren Val (app.py, tactics.py doc file nay)
IMGSZ = 768
CONF_GRID = tuple(round(0.05 * k, 2) for k in range(1, 15))   # 0.05 .. 0.70

# ten run -> (split de train, weights khoi tao, imgsz, epochs GPU, seed). Moi lan chi doi 1 yeu to de so sanh sach.
RECIPES = {
    "group_split": ("group_split", "yolo11s.pt", 768, 40, 0),    # baseline
    "random_split": ("random_split", "yolo11s.pt", 768, 40, 0),  # chi de chung minh leak
    "group_s1024": ("group_split", "yolo11s.pt", 1024, 40, 0),   # bong 33px -> ~44px khi upscale
    "group_s1280": ("group_split", "yolo11s.pt", 1280, 40, 0),
    "group_m1024": ("group_split", "yolo11m.pt", 1024, 40, 0),
    # best epoch cua cac run 40 epoch nam o 39-40 -> co the chua hoi tu. 2 seed de do nhieu khi chon model.
    "group_s768_e80": ("group_split", "yolo11s.pt", 768, 80, 0),
    "group_s768_e80_seed1": ("group_split", "yolo11s.pt", 768, 80, 1),
    "group_s1280_e80": ("group_split", "yolo11s.pt", 1280, 80, 0),
    "group_s1280_e80_seed1": ("group_split", "yolo11s.pt", 1280, 80, 1),
}


@cache
def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def weights(name):
    return RUNS / name / "weights" / "best.pt"


def train(name):
    from ultralytics import YOLO
    split, base, imgsz, epochs, seed = RECIPES[name]
    gpu = _device() == "cuda"
    # GPU: batch 16, so epoch theo recipe. Mac MPS: batch 8, 25 epoch.
    # Khong dung copy_paste: Ultralytics chi copy-paste khi co nhan segmentation -> voi nhan bbox la no-op.
    # best.pt = epoch co fitness tot nhat tren Val (group val) => early stopping hop le, khong cham Test.
    YOLO(base).train(
        data=str(SPLITS / split / "data.yaml"), imgsz=imgsz, epochs=epochs if gpu else 25, batch=16 if gpu else 8,
        device=_device(), project=str(RUNS), name=name, exist_ok=True, workers=2,
        mosaic=1.0, scale=0.5, patience=15, seed=seed,
    )


def val(name, split="test", data=None, **kw):
    """Metric Ultralytics cua run `name` tren `split` cua `data` (mac dinh: split da train)."""
    from ultralytics import YOLO
    data = data or RECIPES[name][0]
    kw.setdefault("imgsz", RECIPES[name][2])
    # MPS (M1 16GB) batch 16 o imgsz > 768 tran bo nho -> metric sai ma khong bao loi (m1024: 0.163 vs 0.871)
    kw.setdefault("batch", 16 if _device() != "mps" or kw["imgsz"] <= IMGSZ else 2)
    m = YOLO(str(weights(name))).val(
        data=str(SPLITS / data / "data.yaml"), split=split, device=_device(),
        verbose=False, plots=False, project=str(RUNS / "_val"), name="val", exist_ok=True, **kw)
    b = m.box
    return {
        "P": b.mp, "R": b.mr, "mAP50": b.map50, "mAP50-95": b.map,
        "AP50": dict(zip(CLASSES, b.ap50)),
        "recall": dict(zip(CLASSES, b.r)),
    }


def _area(b):
    return max(b[3] - b[1], 0) * max(b[4] - b[2], 0)


def _inter(a, b):
    """Dien tich giao cua 2 box [cls, x1, y1, x2, y2, ...]."""
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2]))


def iou(a, b):
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u else 0


def match(preds, gts, thr=0.5):
    """Greedy theo score. Tra ve (tp, fp, fn). Chi so khop khi cung lop va IoU>=thr."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda b: -b[5]):
        best, bj = 0, None
        for j, g in enumerate(gts):
            if j not in used and g[0] == p[0] and (v := iou(p, g)) > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def predict_frame(model, tiles, conf=0.25, imgsz=IMGSZ):
    """tiles: {tile_idx: duong dan anh}. Tra ve box toan cuc [cls,x1,y1,x2,y2,score] (chua merge seam).
    Ca frame (toi da 5 tile) chay trong 1 batch. x_global = t*768 + x_local."""
    order = sorted(tiles)
    if not order:
        return []
    results = model.predict([str(tiles[t]) for t in order], imgsz=imgsz, conf=conf,
                            device=_device(), verbose=False)
    pred = []
    for t, r in zip(order, results):
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            pred.append([int(c), x1 + t * TILE, y1, x2 + t * TILE, y2, s])
    return pred


def apply_conf(boxes, conf):
    """Loc box theo nguong rieng tung lop. conf: {class_id: nguong}."""
    return [b for b in boxes if b[5] >= conf[int(b[0])]]


def pipeline_config():
    """Cau hinh suy luan da chon tren Val boi evaluate(). Chua chay eval -> baseline, conf 0.25."""
    cfg = {"model": "group_split", "imgsz": IMGSZ, "conf": {c: 0.25 for c in CLASSES}}
    if PIPELINE.exists():
        cfg.update(json.loads(PIPELINE.read_text()))
    cfg["conf_id"] = {CLASSES.index(c): t for c, t in cfg["conf"].items()}
    return cfg


def global_nms(boxes, iou_thr=0.45, iomin_thr=0.70):
    """NMS cung lop tren ca panorama. CHI dung trong ablation de chung minh vi sao bi loai:
    tren Val no lam giam F1 (xoa cau thu that dang che nhau)."""
    kept = []
    for b in sorted(boxes, key=lambda x: -x[5]):
        dup = any(b[0] == k[0] and (iou(b, k) >= iou_thr or
                                    _inter(b, k) / max(min(_area(b), _area(k)), 1e-6) >= iomin_thr)
                  for k in kept)
        if not dup:
            kept.append(b)
    return kept


@cache
def _frames(split):
    """{(video_id, timestamp): {tile_idx: stem}} cua split trong group_split (thu tu co dinh)."""
    frames = defaultdict(dict)
    for p in sorted((SPLITS / "group_split" / "images" / split).glob("*.jpg")):
        v, ts, t = parse_name(p.stem)
        frames[(v, ts)][t] = p.stem
    return frames


@cache
def _panorama_preds(name, split):
    """[(pred conf>=0.05 chua merge, GT da gop seam)] cho moi frame cua split (thu tu = _frames(split)).
    Du doan 1 lan o conf thap roi loc lai = giong het du doan o conf cao hon (NMS xet theo score)."""
    from ultralytics import YOLO
    model = YOLO(str(weights(name)))
    frames = _frames(split)
    return [(predict_frame(model, {t: DATA / f"{s}.jpg" for t, s in tiles.items()}, conf=0.05,
                           imgsz=RECIPES[name][2]),
             merge_seam_boxes(gt_boxes_global(v, ts, frames)))
            for (v, ts), tiles in frames.items()]


def _counts(recs, post, conf):
    """(3 lop x [tp, fp, fn]) sau khi loc nguong + hau xu ly `post`."""
    T = np.zeros((len(CLASSES), 3))
    for pred, gt in recs:
        out = post(apply_conf(pred, conf))
        for c in range(len(CLASSES)):
            T[c] += match([b for b in out if b[0] == c], [g for g in gt if g[0] == c])
    return T


def _prf(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "fp": int(fp), "fn": int(fn)}


def tune_conf(name):
    """Nguong rieng tung lop toi da F1 cua lop do tren VAL (sau seam merge). match chi khop cung lop
    nen moi lop toi uu doc lap."""
    recs = _panorama_preds(name, "val")
    best = {}
    for c in range(len(CLASSES)):
        f1 = {t: _prf(*_counts(recs, merge_seam_boxes, defaultdict(lambda: 1.1, {c: t}))[c])["f1"] for t in CONF_GRID}
        best[c] = max(CONF_GRID, key=lambda t: (round(f1[t], 4), -abs(t - 0.25)))
    return best


def seam_ablation(name, split, tuned):
    """Pred tho / gop seam / gop seam + NMS toan cuc (conf 0.25) / gop seam + nguong theo lop (chon tren Val).
    Doi chieu GT chi gop seam: cau thu che nhau la nguoi that nen GT KHONG qua NMS."""
    recs, c25 = _panorama_preds(name, split), {c: 0.25 for c in range(len(CLASSES))}
    variants = {
        "raw (conf 0.25)": (lambda b: b, c25),
        "seam-merged (conf 0.25)": (merge_seam_boxes, c25),
        "seam-merged + global NMS (conf 0.25)": (lambda b: global_nms(merge_seam_boxes(b)), c25),
        "seam-merged + per-class conf": (merge_seam_boxes, tuned),
    }
    res = {}
    for k, (post, conf) in variants.items():
        T = _counts(recs, post, conf)
        res[k] = _prf(*T.sum(0)) | {"ball_f1": _prf(*T[CLASSES.index("Ball")])["f1"]}
    return res


def seam_label_audit(name, split, tuned, save=None):
    """Box Player da gop seam nhung khong khop GT (IoU < 0.5): bao nhieu ca do GT chi gan nhan 1 nua nguoi?
    'Mot phia' = phan box cat o 1 ben seam khop 1 box GT (IoU >= 0.5), ben kia khong co GT nao (IoU < 0.3).
    Moi ca nhu vay bi tinh 1 FP + 1 FN du box gop bao tron nguoi. Chi la chan doan, khong doi cach cham.
    save: duong dan anh luoi crop (do = box gop, xanh = GT, cyan = seam)."""
    import cv2
    from panorama import SEAMS, load_backgrounds, stitch
    frames, bg = _frames(split), (load_backgrounds() if save else None)
    n = one = 0
    crops = []
    for (key, _), (pred, gt) in zip(frames.items(), _panorama_preds(name, split)):
        gts = [g for g in gt if g[0] == 0]
        for m in merge_seam_boxes(apply_conf(pred, tuned)):
            s = next((s for s in SEAMS if m[1] < s < m[3]), None)
            if m[0] != 0 or s is None or any(iou(m, g) >= 0.5 for g in gts):
                continue
            n += 1
            sides = [max([iou(h, g) for g in gts] or [0])
                     for h in ([0, m[1], m[2], s, m[4]], [0, s, m[2], m[3], m[4]])]
            one += max(sides) >= 0.5 and min(sides) < 0.3
            if save:
                img = stitch(*key, frames, bg)[0]
                x0, y0, y1 = s - 110, int(max(0, m[2] - 40)), int(min(TILE, m[4] + 40))
                c = img[y0:y1, x0:s + 110].copy()
                for g in gts:
                    cv2.rectangle(c, (int(g[1]) - x0, int(g[2]) - y0), (int(g[3]) - x0, int(g[4]) - y0), (0, 255, 0), 2)
                cv2.rectangle(c, (int(m[1]) - x0, int(m[2]) - y0), (int(m[3]) - x0, int(m[4]) - y0), (0, 0, 255), 1)
                cv2.line(c, (110, 0), (110, c.shape[0]), (255, 255, 0), 1)
                crops.append(cv2.resize(c, (220, 300)))
    if crops:
        crops += [np.zeros_like(crops[0])] * (-len(crops) % 8)
        assert cv2.imwrite(str(save), np.vstack([np.hstack(crops[i:i + 8]) for i in range(0, len(crops), 8)]))
    return n, one


def evaluate():
    """Gate 2. Moi con so trong README/ablation_results.md deu sinh ra tu ham nay.
    Model va nguong chon tren VAL; Test chi bao cao cho cau hinh da chon."""
    fmt = lambda m: f"{m['P']:.3f} | {m['R']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f}"
    rows = ["# VolleySight - Ablation results (generated by `python3 src/detector.py eval`)\n"]
    (OUT / "eval").mkdir(parents=True, exist_ok=True)

    # 0. Chon model: ung vien group_* da co weights, xep theo mAP@50 tren Val
    cands = {n: val(n, "val") for n in RECIPES if n.startswith("group") and weights(n).exists()}
    best = max(cands, key=lambda n: cands[n]["mAP50"])
    imgsz = RECIPES[best][2]
    rows += ["## Model selection (group val, 2 unseen matches)\n",
             "| Run | Base | imgsz | Epochs | Seed | Precision | Recall | mAP@50 | mAP@50-95 | Ball AP@50 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    rows += [f"| {n}{' **(selected)**' if n == best else ''} | {RECIPES[n][1]} | {RECIPES[n][2]} | {RECIPES[n][3]} | "
             f"{RECIPES[n][4]} | {fmt(m)} | {m['AP50']['Ball']:.3f} |" for n, m in cands.items()]
    by_cfg = defaultdict(list)   # cung (base, imgsz, epochs), khac seed -> do nhieu khi chon model
    for n, m in cands.items():
        by_cfg[RECIPES[n][1:4]].append(m["mAP50"])
    spread = [f"{b} @ {i}, {e} ep: {min(v):.3f}-{max(v):.3f} (n={len(v)})"
              for (b, i, e), v in by_cfg.items() if len(v) > 1]
    rows.append("\nSeed spread (Val mAP@50): " + ("; ".join(spread) or "only one seed per configuration."))

    # 1. Leakage: cung cong thuc (yolo11s, 768), chi khac cach chia
    g_test = val("group_split")
    r_val, r_test = val("random_split", "val"), val("random_split")
    r_on_g = val("random_split", data="group_split")  # model train random, thu tren tran test cua group split
    rows += ["\n## Ablation 1 - Scene leakage (random vs video-grouped split, yolo11s @ 768)\n",
             "| Train split | Eval set | Precision | Recall | mAP@50 | mAP@50-95 |\n|---|---|---|---|---|---|",
             f"| random | random val (leaked arenas) | {fmt(r_val)} |",
             f"| group | group val (2 unseen matches) | {fmt(cands['group_split'])} |",
             f"| random | random test (leaked; only 32 balls) | {fmt(r_test)} |",
             f"| random | group test (79/114 tiles in random train) | {fmt(r_on_g)} |",
             f"| group | group test (unseen match) | {fmt(g_test)} |\n"]

    sel_test = g_test if best == "group_split" else val(best)
    rows += [f"## Per-class ({best}, test)\n", "| Class | AP@50 | Recall |\n|---|---|---|"]
    rows += [f"| {c} | {sel_test['AP50'][c]:.3f} | {sel_test['recall'][c]:.3f} |" for c in CLASSES]

    rows += [f"\n## Ablation 2a - Small ball inference ({best}, test)\n",
             "| Inference | Ball AP@50 | Ball Recall | mAP@50 |\n|---|---|---|---|"]
    up = int(imgsz * 1.5) // 32 * 32
    for label, kw in [(f"standard imgsz={imgsz}", {}), (f"upscale imgsz={up}", {"imgsz": up}),
                      ("TTA augment=True", {"augment": True})]:
        m = sel_test if not kw else val(best, **kw)
        rows.append(f"| {label} | {m['AP50']['Ball']:.3f} | {m['recall']['Ball']:.3f} | {m['mAP50']:.3f} |")

    tuned = tune_conf(best)
    rows += [f"\n## Ablation 2b - Seam merging & per-class confidence ({best}, panorama, IoU 0.5)\n",
             "Configuration chosen on **Val**; Test is report-only. GT is seam-merged only (no NMS). "
             f"Per-class conf tuned on Val: {', '.join(f'{CLASSES[c]} {t:.2f}' for c, t in tuned.items())}.\n",
             "| Split | Predictions | Precision | Recall | F1 | FP | FN | Ball F1 |\n|---|---|---|---|---|---|---|---|"]
    for split in ("val", "test"):
        for k, m in seam_ablation(best, split, tuned).items():
            rows.append(f"| {split} | {k} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                        f"{m['fp']} | {m['fn']} | {m['ball_f1']:.3f} |")

    rows += ["\n## Seam label audit (" + best + ", per-class conf)\n",
             "Merged `Player` boxes that match no GT box (IoU < 0.5), and how many of them hit a **one-sided GT label** "
             "(the person crosses the seam but is annotated only in one tile). Each such case costs 1 FP + 1 FN. "
             "Val crops: `artifacts/eval/seam_label_audit_val.jpg` (red = merged prediction, green = GT, cyan = seam).\n",
             "| Split | Unmatched merged Player boxes | One-sided GT label |\n|---|---|---|"]
    for split in ("val", "test"):
        n, one = seam_label_audit(best, split, tuned, OUT / "eval" / "seam_label_audit_val.jpg" if split == "val" else None)
        rows.append(f"| {split} | {n} | {one} |")

    (OUT / "eval" / "ablation_results.md").write_text("\n".join(rows) + "\n")
    PIPELINE.write_text(json.dumps({"model": best, "imgsz": imgsz, "selected_by": "val mAP@50",
                                    "conf": {CLASSES[c]: t for c, t in tuned.items()}}, indent=2) + "\n")
    print("\n".join(rows))
    print(f"OK -> artifacts/eval/ablation_results.md, {PIPELINE.relative_to(OUT.parent)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "train":
        for n in sys.argv[2:] or ("group_split", "random_split"):
            train(n)
    else:
        evaluate()
