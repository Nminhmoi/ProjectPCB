"""Demo truc quan pipeline tren VisA-PCB (bo doi chung kho hon PKU).

Muc dich: tra loi cau hoi "tren bo co linh kiện thi pipeline nhin thay gi?".
Voi moi subset pcb1-pcb4, chon 2 cap dai dien tu ket qua da do
(`experiments/visa/domain_scale_per_pair_VisA.csv`, clean, min_area=20):

- cap "de"  : toan bo GT duoc bat (gt_center == n_gt) va it blob nhat;
- cap "kho" : nhieu blob gia nhat (n_pred - pred_center lon nhat).

Moi cap xuat 1 panel 2x4: template, test + GT, matches, checkerboard,
difference map, mask sau opening, bbox du doan + GT chieu qua H, bang so lieu.
Cap "de" dau tien con co them anh tung buoc B1-B8.

Nguyen tac: khong sua thuat toan, chi goi lai dung cac ham cua pipeline
(`align_images_robust`, `warp_valid_mask`, `difference_map`,
`binarize_difference`, `extract_bounding_boxes`) voi DEFAULT_* hien hanh.

    python experiments/exp_visa_demo.py
    python experiments/exp_visa_demo.py --max-pred-draw 300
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
from evaluation import (boxes_touch, iou, project_boxes, read_labels)  # noqa: E402
from module_detection import extract_bounding_boxes  # noqa: E402
from module_preprocess import (AlignmentError, DEFAULT_DETECTOR,  # noqa: E402
                               DEFAULT_HYSTERESIS_LOW, DEFAULT_MAX_FEATURES,
                               DEFAULT_MIN_AREA, DEFAULT_OPEN_KSIZE,
                               DEFAULT_THRESHOLD_FLOOR, align_images_robust,
                               binarize_difference, difference_map,
                               warp_valid_mask)
from module_visualization import (draw_checkerboard,  # noqa: E402
                                  draw_feature_matches)

Box = Tuple[float, float, float, float]
SUBSETS = ("pcb1", "pcb2", "pcb3", "pcb4")
TILE_W, TILE_H = 560, 430
HEADER_H = 28
BANNER_H = 52
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Xuat panel demo pipeline tren VisA-PCB.")
    p.add_argument("--data-dir", type=Path, default=Path("data/VisA"))
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "visa_demo")
    p.add_argument("--selection-csv", type=Path,
                   default=SCRIPT_DIR / "visa" / "domain_scale_per_pair_VisA.csv")
    p.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA,
                   help="min_area dung cho ca chon cap (khop CSV) lan phat hien.")
    p.add_argument("--max-pred-draw", type=int, default=200,
                   help="So bbox du doan lon nhat ve len panel (0 = ve tat ca).")
    p.add_argument("--probe-good", type=int, default=0,
                   help="So ung vien 'de' duoc thu can chinh (0 = thu het, de chon NCC cao nhat).")
    p.add_argument("--probe-bad", type=int, default=25,
                   help="So ung vien 'kho' (nhieu blob nhat) duoc thu can chinh.")
    p.add_argument("--probe-cache", type=Path,
                   default=SCRIPT_DIR / "visa_demo" / "alignment_probe.csv",
                   help="Cache ket qua thu can chinh, tranh chay lai 300+ cap moi lan.")
    return p.parse_args(argv)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def probe_alignment(pair: dict) -> Tuple[float, bool]:
    """Chay rieng buoc can chinh de biet NCC/verified (khong chay phat hien)."""
    try:
        _, stats = align_images_robust(
            load_image(Path(pair["template_path"])), load_image(Path(pair["test_path"])),
            max_features=DEFAULT_MAX_FEATURES, detector=DEFAULT_DETECTOR,
        )
        return float(stats.get("ncc", 0.0)), bool(stats.get("verified", False))
    except AlignmentError as exc:
        return float(exc.stats.get("ncc", 0.0)), False


def _load_probe_cache(path: Path) -> Dict[str, Tuple[float, bool]]:
    cache: Dict[str, Tuple[float, bool]] = {}
    if path.is_file():
        for row in _read_csv(path):
            cache[row["pair"]] = (float(row["ncc"]), row["verified"] == "1")
    return cache


def _save_probe_cache(path: Path, cache: Dict[str, Tuple[float, bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair", "ncc", "verified"])
        for pair_id, (ncc, verified) in sorted(cache.items()):
            writer.writerow([pair_id, f"{ncc:.4f}", int(verified)])


def select_pairs(selection_csv: Path, pairs: Sequence[dict],
                 min_area: int = DEFAULT_MIN_AREA, probe_good: int = 0,
                 probe_bad: int = 25, cache_path: Optional[Path] = None
                 ) -> Dict[str, Dict[str, dict]]:
    """Chon 1 cap "de" + 1 cap "kho" cho moi subset tu CSV da do.

    VisA co nhieu cap H hop ly nhung NCC thap vi template la 1 anh Normal co
    dinh con test la bo khac/anh sang khac (domain shift). Vi vay shortlist
    theo so lieu da do, roi thu can chinh de uu tien cap NCC cao (va verified).
    Ket qua thu duoc cache lai.

    Tra ve {subset: {"good": row, "bad": row}}; row la dong CSV kem
    `pair_dict` tro den manifest va `ncc`/`verified` do lai.
    """
    by_id = {str(p["pair_id"]): p for p in pairs}
    rows = [r for r in _read_csv(selection_csv)
            if r["condition"] == "clean" and int(r["min_area"]) == min_area
            and r["align_ok"] == "1" and r["pair"] in by_id]
    if not rows:
        raise RuntimeError(f"Khong co dong CSV phu hop trong {selection_csv}")

    cache = _load_probe_cache(cache_path) if cache_path else {}

    def measured(row: dict) -> dict:
        pair_id = row["pair"]
        if pair_id not in cache:
            cache[pair_id] = probe_alignment(by_id[pair_id])
        ncc, verified = cache[pair_id]
        return {**row, "pair_dict": by_id[pair_id],
                "ncc": round(ncc, 4), "verified": verified}

    def best(candidates: Sequence[dict]) -> dict:
        scored = [measured(r) for r in candidates]
        return max(scored, key=lambda r: (r["verified"], r["ncc"]))

    picks: Dict[str, Dict[str, dict]] = {}
    for subset in SUBSETS:
        subset_rows = [r for r in rows if r["class_name"] == subset]
        if not subset_rows:
            continue
        good_pool = [r for r in subset_rows if int(r["gt_center"]) == int(r["n_gt"])]
        if not good_pool:
            good_pool = subset_rows
        good_candidates = sorted(
            good_pool, key=lambda r: (int(r["n_pred"]), -int(r["n_gt"])))
        if probe_good > 0:
            good_candidates = good_candidates[:probe_good]
        good = best(good_candidates)

        bad_candidates = sorted(
            subset_rows,
            key=lambda r: (int(r["n_pred"]) - int(r["pred_center"]), int(r["n_pred"])),
            reverse=True)
        if probe_bad > 0:
            bad_candidates = bad_candidates[:probe_bad]
        bad_candidates = [r for r in bad_candidates if r["pair"] != good["pair"]]
        bad = best(bad_candidates)

        picks[subset] = {"good": good, "bad": bad}

    if cache_path:
        _save_probe_cache(cache_path, cache)
    return picks


def _center_inside(box: Box, gt: Box) -> bool:
    cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
    gx, gy, gw, gh = gt
    return gx <= cx <= gx + gw and gy <= cy <= gy + gh


def _iou_matches(pred: Sequence[Box], gt: Sequence[Box], threshold: float) -> int:
    pairs = [(iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)
             if iou(p, g) >= threshold]
    pairs.sort(reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp


def run_pair(pair: dict, min_area: int = DEFAULT_MIN_AREA) -> dict:
    """Chay pipeline tren 1 cap VisA va giu lai moi anh trung gian."""
    template = load_image(Path(pair["template_path"]))
    test = load_image(Path(pair["test_path"]))
    start = time.perf_counter()

    try:
        aligned, stats = align_images_robust(
            template, test, max_features=DEFAULT_MAX_FEATURES,
            detector=DEFAULT_DETECTOR,
        )
        align_ok = True
    except AlignmentError as exc:
        aligned = test if test.shape[:2] == template.shape[:2] else \
            cv2.resize(test, (template.shape[1], template.shape[0]))
        stats = exc.stats
        align_ok = False

    valid = None
    if align_ok and stats.get("H") is not None:
        valid = warp_valid_mask(test, stats["H"], template.shape[:2], erode_border=3)

    trace: Dict[str, np.ndarray] = {}
    diff, _ = difference_map(template, aligned, trace=trace)
    mask = binarize_difference(
        diff, threshold_floor=DEFAULT_THRESHOLD_FLOOR,
        open_ksize=DEFAULT_OPEN_KSIZE,
        hysteresis_low=DEFAULT_HYSTERESIS_LOW,
        valid=valid, trace=trace,
    )
    boxes = extract_bounding_boxes(mask, min_area=min_area)

    gt_raw = read_labels(pair.get("label_path"))
    if align_ok and stats.get("H") is not None and gt_raw:
        gt = project_boxes(gt_raw, stats["H"], shape=template.shape[:2])
    else:
        gt = list(gt_raw)

    recall_center = sum(1 for g in gt if any(_center_inside(p, g) for p in boxes))
    precision_touch = sum(1 for p in boxes if any(boxes_touch(p, g) for g in gt))
    metrics = {
        "n_gt": len(gt),
        "n_pred": len(boxes),
        "recall_center": recall_center / len(gt) if gt else float("nan"),
        "precision_touch5": precision_touch / len(boxes) if boxes else float("nan"),
        "tp_iou10": _iou_matches(boxes, gt, 0.1),
        "false_blobs": len(boxes) - precision_touch,
    }
    return {
        "pair": pair, "template": template, "test": test, "aligned": aligned,
        "stats": stats, "align_ok": align_ok, "valid": valid, "trace": trace,
        "diff": diff, "mask": mask, "boxes": boxes, "gt": gt,
        "metrics": metrics, "elapsed_s": time.perf_counter() - start,
        "params": {"min_area": min_area,
                   "threshold_floor": DEFAULT_THRESHOLD_FLOOR,
                   "open_ksize": DEFAULT_OPEN_KSIZE},
    }


def _fit_tile(image: np.ndarray, width: int = TILE_W, height: int = TILE_H) -> np.ndarray:
    """Thu anh vao o co dinh, giu ty le (vien den hai ben)."""
    canvas = np.zeros((height, width, 3), np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ih, iw = image.shape[:2]
    scale = min(width / iw, height / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _tile(image: np.ndarray, title: str) -> np.ndarray:
    body = _fit_tile(image)
    header = np.full((HEADER_H, TILE_W, 3), 30, np.uint8)
    cv2.putText(header, title, (8, 20), FONT, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def _colorize_diff(diff: np.ndarray) -> np.ndarray:
    hi = float(np.percentile(diff, 99.5)) if diff.size else 1.0
    hi = max(hi, 1.0)
    norm = np.clip(diff.astype(np.float32) / hi * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def _draw_boxes(image: np.ndarray, boxes: Sequence[Box],
                color: Tuple[int, int, int], thickness: int = 2,
                label: Optional[str] = None) -> np.ndarray:
    out = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes):
        p1 = (int(round(x)), int(round(y)))
        p2 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(out, p1, p2, color, thickness, cv2.LINE_AA)
        if label and idx == 0:
            cv2.putText(out, label, (p1[0], max(16, p1[1] - 6)),
                        FONT, 0.5, color, 1, cv2.LINE_AA)
    return out


def _info_card(result: dict, kind: str, max_pred_draw: int) -> np.ndarray:
    pair = result["pair"]
    m, s = result["metrics"], result["stats"]
    lines = [
        f"pair      : {pair['pair_id']}",
        f"subset    : {pair['class_name']}",
        f"kind      : {kind}",
        "",
        f"GT        : {m['n_gt']}",
        f"predicted : {m['n_pred']}  ({m['false_blobs']} false)",
        f"recall(center)     : {m['recall_center']:.3f}",
        f"precision(touch 5) : {m['precision_touch5']:.4f}",
        f"TP @IoU0.1         : {m['tp_iou10']}",
        "",
        f"detector  : {s.get('detector', '?')} "
        f"{s.get('inliers', 0)} inliers ({s.get('inlier_ratio', 0) * 100:.0f}%)",
        f"reproj    : {s.get('reprojection_error', float('nan')):.2f} px",
        f"NCC       : {s.get('ncc', float('nan')):.4f}",
        f"align     : {'VERIFIED' if s.get('verified') else 'CHUA VERIFY (NCC < 0.90)'}",
        f"min_area  : {result['params']['min_area']}   "
        f"floor: {result['params']['threshold_floor']}",
    ]
    if max_pred_draw and m["n_pred"] > max_pred_draw:
        lines.append(f"panel ve  : {max_pred_draw} bbox lon nhat")
    canvas = np.full((TILE_H, TILE_W, 3), 18, np.uint8)
    x, y, step = 14, 30, 24
    for line in lines:
        color = (235, 235, 235) if line else (90, 90, 90)
        if line.startswith(("recall", "precision", "TP")):
            color = (160, 230, 255)
        cv2.putText(canvas, line, (x, y), FONT, 0.5, color, 1, cv2.LINE_AA)
        y += step
    return canvas


def build_panel(result: dict, kind: str, max_pred_draw: int = 200) -> np.ndarray:
    """Panel 2x4: dau vao -> can chinh -> phat hien."""
    pair = result["pair"]
    boxes = result["boxes"]
    pred_draw = boxes
    if max_pred_draw and len(boxes) > max_pred_draw:
        pred_draw = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_pred_draw]

    test_gt = _draw_boxes(result["test"], result["gt"], (0, 220, 0), 2, "GT")
    pred_gt = _draw_boxes(result["aligned"], result["gt"], (0, 220, 0), 2, "GT")
    pred_gt = _draw_boxes(pred_gt, pred_draw, (0, 0, 255), 1)

    matches = draw_feature_matches(result["test"], result["template"], result["stats"],
                                   max_width=520) \
        if result["align_ok"] else result["test"]
    checker = draw_checkerboard(result["template"], result["aligned"])

    row1 = [
        _tile(result["template"], "1. Template (Normal)"),
        _tile(test_gt, "2. Test + GT (green)"),
        _tile(matches, "3. ORB inliers"),
        _tile(checker, "4. Homography (checkerboard)"),
    ]
    row2 = [
        _tile(_colorize_diff(result["diff"]), "5. Difference map"),
        _tile(result["trace"].get("after_open", result["mask"]), "6. Mask (Otsu + opening)"),
        _tile(pred_gt, "7. Pred (red) vs GT (green)"),
        _tile(_info_card(result, kind, max_pred_draw), "8. So lieu cap nay"),
    ]
    grid = np.vstack([np.hstack(row1), np.hstack(row2)])

    verdict = "CAP DE (bat du GT, it blob)" if kind == "good" else \
        "CAP KHO (nhieu blob gia / domain shift)"
    if not result["stats"].get("verified"):
        verdict += f"  |  canh bao: NCC {result['stats'].get('ncc', 0):.3f} < 0.90"
    banner = np.full((BANNER_H, grid.shape[1], 3), 0, np.uint8)
    cv2.putText(banner,
                f"{pair['pair_id']} - {pair['class_name']} - VisA-PCB",
                (14, 22), FONT, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, verdict, (14, 43), FONT, 0.52,
                (0, 210, 255) if kind == "good" else (80, 170, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, "pred: red   GT projected through H: green",
                (grid.shape[1] - 430, 43), FONT, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return np.vstack([banner, grid])


def build_steps(result: dict) -> np.ndarray:
    """Luoi 4x3 cac anh trung gian B1-B8 cua mot cap."""
    t = result["trace"]
    tiles = [
        _tile(t.get("gray_template"), "B1. Gray template"),
        _tile(t.get("clahe_template"), "B1. CLAHE template"),
        _tile(t.get("blur_template"), "B6. Blur 3x3"),
        _tile(t.get("erode"), "B6. Erode 5x5"),
        _tile(t.get("dilate"), "B6. Dilate 5x5"),
        _tile(t.get("brighter"), "B6. Test brighter (open/pin-hole)"),
        _tile(t.get("darker"), "B6. Test darker (short/spur)"),
        _tile(_colorize_diff(t.get("diff")), "B6. Difference map"),
        _tile(t.get("binary"), "B7. Otsu + floor"),
        _tile(t.get("after_border"), "B7. Bo vien 8 px"),
        _tile(t.get("after_open"), "B7. Opening"),
        _tile(_draw_boxes(result["aligned"], result["boxes"], (0, 0, 255), 1),
              f"B8. {len(result['boxes'])} bbox"),
    ]
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    banner = np.full((BANNER_H, grid.shape[1], 3), 0, np.uint8)
    cv2.putText(banner,
                f"{result['pair']['pair_id']} - tung buoc B1-B8 tren VisA-PCB",
                (14, 33), FONT, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, grid])


def write_selection(picks: Dict[str, Dict[str, dict]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "selection.csv"
    fields = ["subset", "kind", "pair", "n_gt", "n_pred", "gt_center", "pred_center",
              "tp_iou10", "ncc", "verified", "reason"]
    rows = []
    for subset, item in picks.items():
        for kind in ("good", "bad"):
            r = item[kind]
            reason = ("bat du GT; NCC cao nhat trong nhom it blob" if kind == "good"
                      else "nhieu blob gia nhat; NCC cao nhat trong nhom")
            rows.append({
                "subset": subset, "kind": kind, "pair": r["pair"],
                "n_gt": r["n_gt"], "n_pred": r["n_pred"],
                "gt_center": r["gt_center"], "pred_center": r["pred_center"],
                "tp_iou10": r["tp_iou10"], "ncc": r["ncc"],
                "verified": int(r["verified"]), "reason": reason,
            })
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    pairs = find_pairs(str(args.data_dir))
    if not pairs:
        print(f"[LOI] Khong tim thay pairs_manifest.csv trong '{args.data_dir}'.")
        print("      Xem data/VisA/README.md muc 2 de tai va dung lai manifest.")
        return 1

    picks = select_pairs(args.selection_csv, pairs, args.min_area,
                         probe_good=args.probe_good, probe_bad=args.probe_bad,
                         cache_path=args.probe_cache)
    if not picks:
        print("[LOI] Khong chon duoc cap nao.")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Don panel cu de lan chon cap moi khong bi lan voi anh cu.
    for pattern in ("*_panel.jpg", "steps_*.jpg", "selection.csv"):
        for old in args.out_dir.glob(pattern):
            old.unlink()
    selection_path = write_selection(picks, args.out_dir)
    print(f"Chon cap tu: {args.selection_csv}")
    print(f"min_area    : {args.min_area}")
    print(f"Xuat anh    : {args.out_dir}")
    print("=" * 70)

    first_good_done = False
    failures = 0
    for subset, item in picks.items():
        for kind in ("good", "bad"):
            pair = item[kind]["pair_dict"]
            print(f"[{subset}/{kind}] {pair['pair_id']} ...", end=" ", flush=True)
            try:
                result = run_pair(pair, min_area=args.min_area)
            except Exception as exc:  # noqa: BLE001 - demo, in loi roi di tiep
                failures += 1
                print(f"LOI: {exc}")
                continue
            panel = build_panel(result, kind, args.max_pred_draw)
            panel_path = args.out_dir / f"{pair['pair_id']}_{kind}_panel.jpg"
            cv2.imwrite(str(panel_path), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
            m = result["metrics"]
            print(f"{m['n_pred']} pred / {m['n_gt']} GT, "
                  f"R={m['recall_center']:.3f}, P(touch5)={m['precision_touch5']:.4f}, "
                  f"{result['elapsed_s']:.2f}s -> {panel_path.name}")

            if kind == "good" and not first_good_done:
                steps = build_steps(result)
                steps_path = args.out_dir / f"steps_{pair['pair_id']}.jpg"
                cv2.imwrite(str(steps_path), steps, [cv2.IMWRITE_JPEG_QUALITY, 85])
                print(f"    them anh tung buoc -> {steps_path.name}")
                first_good_done = True

    print("=" * 70)
    print(f"Da ghi {selection_path.name} va panel vao {args.out_dir}")
    if failures:
        print(f"[CANH BAO] {failures} cap loi khi chay.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
