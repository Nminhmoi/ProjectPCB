"""D1: do lai recall voi nhan GT da chieu qua homography.

Van de: cac script do hien tai so bbox phat hien (toa do template, sau warp)
voi nhan GT (toa do anh test) ma khong chieu GT qua H. Voi 690 cap trung khit
thi khong sao, nhung 3 cap lech san 7/28/47 px lam phat hien dung bi cham la
"truot" (NUMBERS_AUDIT.md muc 3).

Script nay:
1. Chay pipeline voi dung DEFAULT_* (dung exp_detection_params.prepare/detect).
2. Chieu GT test -> template: H khi clean, H @ H_true khi resample.
3. Do recall/precision theo 4 tieu chi:
   - cham nhau, dung sai 5 px (tieu chi cu, de noi voi so da bao cao)
   - tam blob nam trong GT
   - IoU >= 0.1 (ghep 1-1)
   - IoU >= 0.5 (ghep 1-1)
4. Ghi bang GT-level cho phan tich dinh tinh D2.

    python experiments/exp_gt_projection.py --limit 3      # thu code
    python experiments/exp_gt_projection.py                # full 693 x 2 (~12 phut)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from dataset_utils import find_pairs, load_image  # noqa: E402
from evaluation import (boxes_touch, iou, project_boxes, read_labels,  # noqa: E402
                        synthetic_warp)
from exp_detection_params import (BASELINE, VALID_ERODE, config_name,  # noqa: E402
                                  detect)
from module_preprocess import (AlignmentError, align_images_robust,  # noqa: E402
                               difference_map)

Box = Tuple[float, float, float, float]
IOU_LOW, IOU_HIGH = 0.1, 0.5


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Do lai recall voi GT da chieu qua H (D1).")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--conditions", nargs="+", default=["clean", "resample"],
                   choices=["clean", "resample"])
    p.add_argument("--limit", type=int, default=0, help="Chi chay N cap dau (thu code).")
    p.add_argument("--per-class", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warp-angle", type=float, default=3.0)
    p.add_argument("--warp-shift", type=float, default=40.0)
    p.add_argument("--warp-scale", type=float, default=0.03)
    return p.parse_args(argv)


def prepare_with_h(pair, condition: str, ns: argparse.Namespace):
    """Giong exp_detection_params.prepare nhung tra them H va H_true.

    Giu dong bo voi prepare goc; khac biet duy nhat la tra them homography de
    chieu nhan GT. Khong sua prepare goc de tranh lam doi cot CSV da chot.
    """
    template = load_image(Path(pair["template_path"]))
    test = load_image(Path(pair["test_path"]))
    h, w = template.shape[:2]
    test_mask = None
    H_true = None
    if condition == "resample":
        test, test_mask, H_true = synthetic_warp(
            test, str(pair["pair_id"]), ns.seed, ns.warp_angle, ns.warp_shift, ns.warp_scale)
    try:
        aligned, stats = align_images_robust(template, test, test_mask=test_mask)
        H = stats["H"]
        info = {"align_ok": True, "align_detector": stats["detector"],
                "align_ncc": stats.get("ncc", float("nan")),
                "align_verified": stats.get("verified", True)}
    except AlignmentError:
        aligned = test if test.shape[:2] == (h, w) else cv2.resize(test, (w, h))
        H = None
        info = {"align_ok": False, "align_detector": "", "align_ncc": float("nan"),
                "align_verified": False}

    valid = None
    if H is not None:
        src = test_mask if test_mask is not None else np.full(test.shape[:2], 255, np.uint8)
        valid = cv2.warpPerspective(src, H, (w, h), flags=cv2.INTER_NEAREST)
        k = 2 * VALID_ERODE + 1
        valid = cv2.erode(valid, np.ones((k, k), np.uint8))
    diff, _ = difference_map(template, aligned)
    return template, diff, valid, info, H, H_true


def assign_iou(pred: Sequence[Box], gt: Sequence[Box], threshold: float) -> Dict[int, Tuple[int, float]]:
    """Ghep 1-1 tham lam theo IoU giam dan; tra ve {gt_index: (pred_index, iou)}."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            value = iou(p, g)
            if value >= threshold:
                pairs.append((value, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, out = set(), set(), {}
    for value, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out[j] = (i, value)
    return out


def center_inside(box: Box, gt: Box) -> bool:
    cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
    gx, gy, gw, gh = gt
    return gx <= cx <= gx + gw and gy <= cy <= gy + gh


def center_distance(box: Box, gt: Box) -> float:
    return float(np.hypot(box[0] + box[2] / 2.0 - (gt[0] + gt[2] / 2.0),
                          box[1] + box[3] / 2.0 - (gt[1] + gt[3] / 2.0)))


def gt_valid_fraction(gt: Box, valid: Optional[np.ndarray]) -> float:
    if valid is None:
        return 1.0
    h, w = valid.shape[:2]
    x0, y0 = max(0, int(gt[0])), max(0, int(gt[1]))
    x1, y1 = min(w, int(gt[0] + gt[2])), min(h, int(gt[1] + gt[3]))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.count_nonzero(valid[y0:y1, x0:x1])) / float((x1 - x0) * (y1 - y0))


def evaluate_pair(pair, condition, ns, cfg):
    """Tra ve (rows GT-level, row tong hop cho cap nay)."""
    template, diff, valid, info, H, H_true = prepare_with_h(pair, condition, ns)
    _, pred = detect(diff, valid, cfg)
    gt_raw = read_labels(pair.get("label_path"))

    if H is not None and gt_raw:
        H_gt = H if H_true is None else (H @ H_true)
        gt = project_boxes(gt_raw, H_gt, shape=template.shape[:2])
        projected = True
    else:
        gt = list(gt_raw)
        projected = False

    assign_low = assign_iou(pred, gt, IOU_LOW) if projected else {}
    assign_high = assign_iou(pred, gt, IOU_HIGH) if projected else {}
    pred_hit_iou = {i for i, _ in assign_low.values()}
    pred_hit_center = sum(1 for p in pred if any(center_inside(p, g) for g in gt))
    pred_hit_touch = sum(1 for p in pred if any(boxes_touch(p, g) for g in gt))
    pred_hit_touch_raw = sum(1 for p in pred if any(boxes_touch(p, g) for g in gt_raw))

    rows = []
    for j, g in enumerate(gt):
        best_iou, best_pred, best_dist = 0.0, -1, float("nan")
        for i, p in enumerate(pred):
            value = iou(p, g)
            if value > best_iou:
                best_iou, best_pred, best_dist = value, i, center_distance(p, g)
        raw_gt = gt_raw[j] if j < len(gt_raw) else g
        raw_best = max((iou(p, raw_gt) for p in pred), default=0.0)
        rows.append({
            "pair": pair["pair_id"], "class_name": pair.get("class_name", ""),
            "condition": condition, "gt_index": j, "n_gt": len(gt), "n_pred": len(pred),
            "gt_x": round(g[0], 2), "gt_y": round(g[1], 2),
            "gt_w": round(g[2], 2), "gt_h": round(g[3], 2),
            "gt_in_valid": round(gt_valid_fraction(g, valid), 3),
            "best_iou": round(best_iou, 4), "best_pred": best_pred,
            "dist_center_px": round(best_dist, 2) if best_pred >= 0 else "",
            "center_in_gt": int(any(center_inside(p, g) for p in pred)),
            "touch5_proj": int(any(boxes_touch(p, g) for p in pred)),
            "hit_iou10": int(j in assign_low),
            "hit_iou50": int(j in assign_high),
            "touch5_raw": int(any(boxes_touch(p, raw_gt) for p in pred)),
            "best_iou_raw": round(raw_best, 4),
            "align_ok": int(info["align_ok"]), "projected": int(projected),
        })

    summary = {
        "condition": condition, "n_gt": len(gt), "n_pred": len(pred),
        "align_failed": int(not info["align_ok"]),
        "recall_touch5_raw": sum(r["touch5_raw"] for r in rows),
        "precision_touch5_raw": pred_hit_touch_raw,
        "recall_touch5": sum(r["touch5_proj"] for r in rows),
        "precision_touch5": pred_hit_touch,
        "recall_center": sum(r["center_in_gt"] for r in rows),
        "precision_center": pred_hit_center,
        "recall_iou10": sum(r["hit_iou10"] for r in rows),
        "precision_iou10": len(pred_hit_iou),
        "recall_iou50": sum(r["hit_iou50"] for r in rows),
        "precision_iou50": len(assign_high),
    }
    summary["missed_center"] = summary["n_gt"] - summary["recall_center"]
    return rows, summary


def pct(a: float, b: float) -> float:
    return a / b if b else float("nan")


def print_summary(condition: str, s: Dict[str, float]) -> None:
    n_gt, n_pred = s["n_gt"], s["n_pred"]
    print(f"\n=== {condition} ===  n_gt={n_gt}  n_pred={n_pred}"
          f"  align_failed={s['align_failed']}")
    print(f"  {'tieu chi':<26}{'recall':>9}{'precision':>11}{'TP':>7}")
    lines = [
        ("cham 5px (raw, cu)", "recall_touch5_raw", "precision_touch5_raw", n_gt),
        ("cham 5px (GT chieu H)", "recall_touch5", "precision_touch5", n_gt),
        ("tam blob trong GT", "recall_center", "precision_center", n_gt),
        ("IoU >= 0.1 (1-1)", "recall_iou10", "precision_iou10", n_gt),
        ("IoU >= 0.5 (1-1)", "recall_iou50", "precision_iou50", n_gt),
    ]
    for label, rkey, pkey, _ in lines:
        r = pct(s[rkey], n_gt)
        p = pct(s[pkey], n_pred)
        print(f"  {label:<26}{r:>9.5f}{p:>11.5f}{int(s[rkey]):>7}")


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pick_pairs(pairs, args):
    if args.per_class > 0:
        kept, count = [], {}
        for pair in pairs:
            name = str(pair["class_name"])
            if count.get(name, 0) < args.per_class:
                kept.append(pair)
                count[name] = count.get(name, 0) + 1
        pairs = kept
    if args.limit > 0:
        pairs = pairs[: args.limit]
    return pairs


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = BASELINE
    name = config_name(cfg)
    pairs = pick_pairs(find_pairs(str(args.data_dir)), args)
    if not pairs:
        print(f"[LOI] Khong co cap anh nao trong '{args.data_dir}'.")
        return 1

    print(f"Cau hinh        : {name} (floor={cfg[0]}, open={cfg[1]}, "
          f"hysteresis={cfg[2]:g}, area={cfg[3]})")
    print(f"Du lieu         : {len(pairs)} cap x {len(args.conditions)} dieu kien")
    print("Nguyen tac      : GT test -> template qua H (va H_true khi resample)")

    ns = argparse.Namespace(seed=args.seed, warp_angle=args.warp_angle,
                            warp_shift=args.warp_shift, warp_scale=args.warp_scale)
    all_rows, summaries = [], []
    start = time.time()
    for condition in args.conditions:
        rows_cond, totals = [], None
        for order, pair in enumerate(pairs, start=1):
            rows, summary = evaluate_pair(pair, condition, ns, cfg)
            rows_cond.extend(rows)
            if totals is None:
                totals = summary
            else:
                for key, value in summary.items():
                    if isinstance(value, int) and key not in ("condition",):
                        totals[key] += value
            if order % 50 == 0 or order == len(pairs):
                print(f"  [{condition}] {order}/{len(pairs)} cap, {time.time() - start:.0f}s",
                      flush=True)
        totals["condition"] = condition
        summaries.append(totals)
        all_rows.extend(rows_cond)
        print_summary(condition, totals)

    write_csv(all_rows, args.output_dir / "gt_projection_per_gt.csv")
    write_csv(summaries, args.output_dir / "gt_projection_summary.csv")

    missed = [r for r in all_rows if not r["center_in_gt"] and r["align_ok"]]
    print(f"\nGT van bi sot theo tieu chi 'tam blob trong GT': {len(missed)}")
    for r in missed:
        print(f"  {r['condition']:<8} {r['pair']:<26} {r['class_name']:<16}"
              f" gt#{r['gt_index']} best_iou={r['best_iou']:.3f}"
              f" raw_touch5={r['touch5_raw']} in_valid={r['gt_in_valid']:.2f}")

    print(f"\nTong thoi gian: {time.time() - start:.0f}s")
    print(f"Da ghi: {args.output_dir / 'gt_projection_per_gt.csv'}")
    print(f"        {args.output_dir / 'gt_projection_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
