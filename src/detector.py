"""Phase 2 - Train YOLO, danh gia, va 2 thi nghiem ablation.

python3 src/detector.py train   # train group_split (model chinh) + random_split (chi de chung minh leak)
python3 src/detector.py eval    # ablation -> artifacts/eval/ablation_results.md
"""
import sys
from collections import defaultdict

import numpy as np

from data_split import CLASSES, DATA, OUT, parse_name
from panorama import TILE, gt_boxes_global, merge_seam_boxes

RUNS = OUT / "runs"
SPLITS = OUT / "splits"
IMGSZ = 768


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# A100/CUDA: batch 16, 40 epoch. Mac MPS: batch 8, 25 epoch (nhe hon cho may ca nhan)
_GPU = _device() == "cuda"
EPOCHS, BATCH = (40, 16) if _GPU else (25, 8)


def weights(name):
    return RUNS / name / "weights" / "best.pt"


def train(name):
    from ultralytics import YOLO
    model = YOLO("yolo11s.pt")
    # copy_paste/mosaic/scale: tang du lieu giup bong nho (~33px) de hoc hon
    model.train(
        data=str(SPLITS / name / "data.yaml"), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH,
        device=_device(), project=str(RUNS), name=name, exist_ok=True, workers=2,
        mosaic=1.0, copy_paste=0.3, scale=0.5, patience=15, seed=0,
    )


def val(name, split_name, split="test", **kw):
    """Tra ve dict metric (per-class AP50, recall, mAP50, mAP50-95)."""
    from ultralytics import YOLO
    m = YOLO(str(weights(name))).val(
        data=str(SPLITS / split_name / "data.yaml"), split=split, device=_device(),
        batch=16, verbose=False, plots=False, **kw)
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


def seam_ablation(name="group_split", split="test"):
    """Tile cua 1 split -> box toan cuc. So sanh pred tho / da gop seam / gop seam + NMS toan cuc,
    doi chieu GT da gop seam (moi vat the 1 box => nua-nguoi o 2 tile cua pred tho bi tinh FP/FN).
    GT KHONG qua NMS: cau thu che nhau la nguoi that."""
    from ultralytics import YOLO
    model = YOLO(str(weights(name)))
    frames = defaultdict(dict)
    for p in sorted((SPLITS / "group_split" / "images" / split).glob("*.jpg")):
        v, ts, t = parse_name(p.stem)
        frames[(v, ts)][t] = p.stem
    variants = {"raw": lambda b: b, "seam-merged": merge_seam_boxes,
                "seam-merged + global NMS": lambda b: global_nms(merge_seam_boxes(b))}
    totals = {k: np.zeros(3) for k in variants}
    for (v, ts), tiles in frames.items():
        gt = merge_seam_boxes(gt_boxes_global(v, ts, frames))
        pred = predict_frame(model, {t: DATA / f"{s}.jpg" for t, s in tiles.items()})
        for k, fn in variants.items():
            totals[k] += match(fn(pred), gt)
    res = {}
    for k, (tp, fp, fn) in totals.items():
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[k] = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "fp": int(fp), "fn": int(fn)}
    return res


def evaluate():
    """Gate 2. Moi con so trong README/ablation_results.md deu sinh ra tu ham nay."""
    fmt = lambda m: f"{m['P']:.3f} | {m['R']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f}"
    g_val, r_val = val("group_split", "group_split", "val"), val("random_split", "random_split", "val")
    g_test, r_test = val("group_split", "group_split"), val("random_split", "random_split")
    r_on_g = val("random_split", "group_split")  # model train random, thu tren tran test cua group split
    rows = ["# VolleySight - Ablation results (generated by `python3 src/detector.py eval`)\n",
            "## Ablation 1 - Scene leakage (random vs video-grouped split)\n",
            "| Train split | Eval set | Precision | Recall | mAP@50 | mAP@50-95 |\n|---|---|---|---|---|---|",
            f"| random | random val (leaked arenas) | {fmt(r_val)} |",
            f"| group | group val (2 unseen matches) | {fmt(g_val)} |",
            f"| random | random test (leaked; only 32 balls) | {fmt(r_test)} |",
            f"| random | group test (79/114 tiles in random train) | {fmt(r_on_g)} |",
            f"| group | group test (unseen match) | {fmt(g_test)} |\n",
            "## Per-class (group_split, test)\n",
            "| Class | AP@50 | Recall |\n|---|---|---|"]
    rows += [f"| {c} | {g_test['AP50'][c]:.3f} | {g_test['recall'][c]:.3f} |" for c in CLASSES]

    rows.append("\n## Ablation 2a - Small ball inference (group_split, test)\n")
    rows.append("| Inference | Ball AP@50 | Ball Recall | mAP@50 |\n|---|---|---|---|")
    for label, kw in [("standard imgsz=768", {}), ("upscale imgsz=1152", {"imgsz": 1152}),
                      ("TTA augment=True", {"augment": True})]:
        m = g_test if not kw else val("group_split", "group_split", **kw)
        rows.append(f"| {label} | {m['AP50']['Ball']:.3f} | {m['recall']['Ball']:.3f} | {m['mAP50']:.3f} |")

    rows.append("\n## Ablation 2b - Seam merging (panorama, IoU 0.5, conf 0.25)\n")
    rows.append("Configuration chosen on **Val**; Test is report-only. GT is seam-merged only (no NMS).\n")
    rows.append("| Split | Predictions | Precision | Recall | F1 | FP | FN |\n|---|---|---|---|---|---|---|")
    for split in ("val", "test"):
        for k, m in seam_ablation(split=split).items():
            rows.append(f"| {split} | {k} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fp']} | {m['fn']} |")

    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    (OUT / "eval" / "ablation_results.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "train":
        for n in ("group_split", "random_split"):
            train(n)
    else:
        evaluate()
