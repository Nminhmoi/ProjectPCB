"""Quet nguong kich thuoc (min_area) tren mot bo du lieu bat ky, GT chieu qua H.

Vi sao co script nay: PKU co dom loi rat nho (vai chuc px) nen `min_area = 20`
la hop ly. VisA-PCB co dom loi lon hon nhieu (trung vi ~4.000 px) nhung nen
linh kien sinh ra hang tram dom nhieu nho -> cung mot nguong khong con phu hop.
Script do cung mot nguong tren ca hai bo de tra loi: recall/precision thay doi
the nao khi doi diem lam viec, va bao nhieu phan "tut" la do nguong chu khong
phai do thuat toan.

Dung lai nguyen cach do cua D1 (`exp_gt_projection`): GT test -> template qua H,
ghep 1-1 theo IoU, them tieu chi "tam blob trong GT".

    python experiments/exp_domain_scale.py --data-dir data/VisA --output-dir experiments/visa
    python experiments/exp_domain_scale.py --data-dir data/PKU-Market-PCB --min-areas 20 100 500
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from dataset_utils import find_pairs  # noqa: E402
from evaluation import (boxes_touch, project_boxes, read_labels)  # noqa: E402
from exp_detection_params import BASELINE, detect  # noqa: E402
from exp_gt_projection import (assign_iou, center_inside,  # noqa: E402
                               prepare_with_h, IOU_HIGH, IOU_LOW)

FIELDS_SUMMARY = ["dataset", "condition", "min_area", "n_pairs", "n_gt", "n_pred", "align_failed",
                  "gt_center", "pred_center", "gt_touch5", "pred_touch5",
                  "tp_iou10", "tp_iou50", "recall_center", "precision_center",
                  "recall_touch5", "precision_touch5", "recall_iou10", "precision_iou10",
                  "f1_center", "false_blobs_per_img"]
FIELDS_PAIR = ["pair", "class_name", "condition", "min_area", "n_gt", "n_pred", "align_ok",
               "gt_center", "pred_center", "gt_touch5", "pred_touch5",
               "tp_iou10", "tp_iou50"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quet min_area tren mot bo du lieu (GT chieu H).")
    p.add_argument("--data-dir", type=Path, default=Path("data/VisA"))
    p.add_argument("--condition", default="clean", choices=["clean", "resample"],
                   help="clean = cap goc; resample = nan lech gia lap (nhu D1).")
    p.add_argument("--min-areas", type=int, nargs="+", default=[20, 200, 500, 1000, 2000, 4000])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--per-class", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warp-angle", type=float, default=3.0)
    p.add_argument("--warp-shift", type=float, default=40.0)
    p.add_argument("--warp-scale", type=float, default=0.03)
    return p.parse_args(argv)


def div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def summarize(dataset: str, condition: str, area: int,
              rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    tot = {k: sum(int(r[k]) for r in rows) for k in
           ("n_gt", "n_pred", "gt_center", "pred_center", "gt_touch5", "pred_touch5",
            "tp_iou10", "tp_iou50")}
    failed = sum(1 - int(r["align_ok"]) for r in rows)
    rc, pc = div(tot["gt_center"], tot["n_gt"]), div(tot["pred_center"], tot["n_pred"])
    rt, pt = div(tot["gt_touch5"], tot["n_gt"]), div(tot["pred_touch5"], tot["n_pred"])
    out = {"dataset": dataset, "condition": condition, "min_area": area,
           "n_pairs": len(rows), "align_failed": failed,
           "recall_center": rc, "precision_center": pc, "f1_center": f1(pc, rc),
           "recall_touch5": rt, "precision_touch5": pt,
           "recall_iou10": div(tot["tp_iou10"], tot["n_gt"]),
           "precision_iou10": div(tot["tp_iou10"], tot["n_pred"]),
           "false_blobs_per_img": div(tot["n_pred"] - tot["pred_center"], len(rows))}
    out.update(tot)
    return out


def write_csv(rows: List[Dict[str, object]], path: Path, fields: Sequence[str]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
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
    pairs = pick_pairs(find_pairs(str(args.data_dir)), args)
    if not pairs:
        print(f"[LOI] Khong co cap anh nao trong '{args.data_dir}'.")
        return 1

    dataset = Path(args.data_dir).name
    ns = argparse.Namespace(seed=args.seed, warp_angle=args.warp_angle,
                            warp_shift=args.warp_shift, warp_scale=args.warp_scale)
    print(f"Du lieu: {len(pairs)} cap ({dataset}) x {len(args.min_areas)} nguong min_area")
    print(f"Cau hinh goc: floor={BASELINE[0]}, open={BASELINE[1]}, "
          f"hysteresis={BASELINE[2]:g}; chi doi min_area")

    per_pair: List[Dict[str, object]] = []
    start = time.time()
    multi = len(args.min_areas) > 1
    for order, pair in enumerate(pairs, start=1):
        template, diff, valid, info, H, H_true = prepare_with_h(
            pair, args.condition, ns)
        gt_raw = read_labels(pair.get("label_path"))
        if H is not None and gt_raw:
            H_gt = H if H_true is None else (H @ H_true)
            gt = project_boxes(gt_raw, H_gt, shape=template.shape[:2])
        else:
            gt = list(gt_raw)
        for area in args.min_areas:
            cfg = (BASELINE[0], BASELINE[1], BASELINE[2], int(area))
            _, pred = detect(diff, valid, cfg)
            assign_low = assign_iou(pred, gt, IOU_LOW)
            assign_high = assign_iou(pred, gt, IOU_HIGH)
            per_pair.append({
                "pair": pair["pair_id"], "class_name": pair.get("class_name", ""),
                "condition": args.condition,
                "min_area": int(area), "n_gt": len(gt), "n_pred": len(pred),
                "align_ok": int(info["align_ok"]),
                "gt_center": sum(1 for g in gt if any(center_inside(p, g) for p in pred)),
                "pred_center": sum(1 for p in pred if any(center_inside(p, g) for g in gt)),
                "gt_touch5": sum(1 for g in gt if any(boxes_touch(p, g) for p in pred)),
                "pred_touch5": sum(1 for p in pred if any(boxes_touch(p, g) for g in gt)),
                "tp_iou10": len(assign_low), "tp_iou50": len(assign_high),
            })
        if order % 50 == 0 or order == len(pairs):
            print(f"  {order}/{len(pairs)} cap, {time.time() - start:.0f}s", flush=True)

    summary = [summarize(dataset, args.condition, area,
                         [r for r in per_pair if int(r["min_area"]) == area])
               for area in args.min_areas]

    print(f"\n{'min_area':>9}{'n_pred':>9}{'align_fail':>11}{'recall':>10}{'precision':>11}"
          f"{'F1':>8}{'R@iou10':>10}{'false/img':>11}")
    for s in summary:
        print(f"{s['min_area']:>9}{s['n_pred']:>9}{s['align_failed']:>11}"
              f"{s['recall_center']:>10.4f}{s['precision_center']:>11.4f}"
              f"{s['f1_center']:>8.4f}{s['recall_iou10']:>10.4f}"
              f"{s['false_blobs_per_img']:>11.1f}")

    out = args.output_dir
    write_csv(summary, out / f"domain_scale_summary_{dataset}.csv", FIELDS_SUMMARY)
    write_csv(per_pair, out / f"domain_scale_per_pair_{dataset}.csv", FIELDS_PAIR)
    print(f"\nDa ghi: {out / f'domain_scale_summary_{dataset}.csv'}")
    print(f"        {out / f'domain_scale_per_pair_{dataset}.csv'}")
    print(f"Tong thoi gian: {time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
