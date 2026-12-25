"""Test nhanh cho pipeline: pytest tests/test_pipeline.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_split import assign_group_split, audit, parse_name, read_boxes, videos_of, DATA  # noqa: E402
from panorama import GT_SEAM_PAIRS, gt_boxes_global, index_frames, merge_seam_boxes, stitch  # noqa: E402
from detector import apply_conf  # noqa: E402
from tactics import get_H, project, smooth_libero, voronoi_half  # noqa: E402


def test_group_split_has_no_shared_video():
    stems, _, empty, _ = audit()
    sp = assign_group_split(stems)
    assert videos_of(sp["train"]).isdisjoint(videos_of(sp["val"]) | videos_of(sp["test"]))
    assert videos_of(sp["val"]).isdisjoint(videos_of(sp["test"]))
    assert len(empty) == 2


def test_empty_label_file_parses():
    assert read_boxes(DATA / "maJM7QoN7-2935.532_4.txt") == []
    assert read_boxes(DATA / "maJM7QoN7-2945.532_4.txt") == []


def test_read_boxes_drops_repeated_label_lines():
    # frame nay bi xuat nhan lap moi dong 30 lan
    f = DATA / "manyjMqPB-2928.567_2.txt"
    assert len(read_boxes(f, dedup=False)) == 300
    assert len(read_boxes(f)) == 10


def test_seam_merge_joins_split_box_and_keeps_others():
    left = [0, 700, 100, 768, 300, 0.9]
    right = [0, 768, 110, 820, 310, 0.8]
    far = [0, 1000, 100, 1080, 300, 0.7]
    out = merge_seam_boxes([left, right, far])
    assert len(out) == 2
    m = min(out, key=lambda b: b[1])
    assert (m[1], m[3]) == (700, 820)


def test_seam_merge_keeps_occluded_players_and_identical_boxes():
    # 2 cau thu dung che nhau (khong o seam) la 2 nguoi that -> khong duoc xoa
    a, b = [0, 1000, 100, 1080, 300, 0.9], [0, 1010, 130, 1085, 320, 0.8]
    assert len(merge_seam_boxes([a, b])) == 2
    # box trung y het nhau ngoai seam khong bi dung cham; cap o seam van duoc gop dung 1 lan
    left, right = [0, 700, 100, 768, 300, 0.9], [0, 768, 110, 820, 310, 0.8]
    out = merge_seam_boxes([a, list(a), left, right])
    assert len(out) == 3 and sum(o == a for o in out) == 2


def test_seam_merge_on_real_data():
    frames = index_frames()
    removed = sum(len(g) - len(merge_seam_boxes(g)) for g in (gt_boxes_global(v, t, frames) for v, t in frames))
    assert removed == GT_SEAM_PAIRS == 66


def test_stitch_marks_missing_tiles():
    frames = index_frames()
    key = next(k for k in sorted(frames) if k[0] == "maJM7QoN7")  # tran nay khong co tile _0
    pano, real = stitch(*key, frames, bg={})
    assert pano.shape == (768, 3840, 3)
    assert not real[0] and real.tolist() == [t in frames[key] for t in range(5)]


def test_homography_maps_calibration_corners():
    H = get_H("mak0QV2pk")
    from tactics import _CALIB
    c = _CALIB["mak0QV2pk"]
    out = project(H, c["img_pts"])
    assert np.abs(out - np.array(c["court_pts"])).max() < 1e-3


def test_voronoi_conserves_half_court_area():
    pts = np.array([[1.0, 2.0], [4.0, 7.0], [8.0, 4.0]])
    areas, dead, cov = voronoi_half(pts, 0.0)
    assert abs(sum(areas) - 81.0) < 1e-6 and 0 <= cov <= 100


def test_apply_conf_is_per_class():
    boxes = [[0, 0, 0, 1, 1, 0.38], [2, 0, 0, 1, 1, 0.38], [1, 0, 0, 1, 1, 0.9]]
    out = apply_conf(boxes, {0: 0.40, 1: 0.40, 2: 0.35})
    assert [b[0] for b in out] == [2, 1]


def test_smooth_libero_one_per_team_by_majority_vote():
    from collections import defaultdict, deque
    votes = defaultdict(lambda: deque(maxlen=5))
    mk = lambda i, team, lib: {"track_id": i, "team": team, "is_libero": lib}
    for lib in (True, True, False):           # track 1: Libero 2/3 khung, track 2: 1/3 khung
        ps = [mk(1, "TEAM_LEFT", lib), mk(2, "TEAM_LEFT", not lib), mk(3, "TEAM_RIGHT", False)]
        smooth_libero(ps, votes)
    assert [p["is_libero"] for p in ps] == [True, False, False]


if __name__ == "__main__":  # chay khong can pytest: python3 tests/test_pipeline.py
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
