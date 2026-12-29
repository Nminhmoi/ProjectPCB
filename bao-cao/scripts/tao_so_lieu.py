#!/usr/bin/env python3
"""Sinh số liệu của báo cáo từ các file CSV trong repo ProjectPCB.

    python3 scripts/tao_so_lieu.py <thư mục repo ProjectPCB>

Kết quả ghi vào data/:
    so-lieu.tex   từng số, dùng trong bài bằng \\SoLieu{khóa}
    bang-*.tex    các dòng của bảng, dùng bằng \\DongBang{tên}
    *.dat         dữ liệu cho biểu đồ pgfplots

Chỉ dùng thư viện chuẩn. Muốn thêm số: gọi `ghi_so` trong hàm của phần tương ứng.
"""

import csv
import statistics as st
import sys
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CAU_HINH_CHOT = "floor20_open2_single_area20"
CAU_HINH_CU = "floor30_open3_single_area20"

LOP = {  # tên trong CSV -> tên trong báo cáo
    "Open_circuit": "Hở mạch",
    "Short": "Chập mạch",
    "Mouse_bite": "Chuột cắn",
    "Spur": "Gai đồng",
    "Spurious_copper": "Đồng thừa",
    "Missing_hole": "Thiếu lỗ khoan",
}

so_lieu = {}


# ---------- Tiện ích ----------
def so(gia_tri, le=0):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn."""
    tron = Decimal(str(gia_tri)).quantize(Decimal(1).scaleb(-le), ROUND_HALF_UP)
    return f"{tron:,.{le}f}".translate(str.maketrans(",.", ".,"))


def ghi_so(khoa, gia_tri, le=0):
    if khoa in so_lieu:
        raise KeyError(f"Trùng khóa số liệu: {khoa}")
    so_lieu[khoa] = so(gia_tri, le)


def ghi_file(ten, dong):
    noi_dung = "% Sinh tự động bởi scripts/tao_so_lieu.py, không sửa tay.\n" if ten.endswith(".tex") else ""
    (DATA / ten).write_text(noi_dung + "\n".join(dong) + "\n", encoding="utf-8")


def ghi_bang(ten, dong):
    ghi_file(f"bang-{ten}.tex", [" & ".join(o) + r" \\" for o in dong])


def to_dam(cot, tot_nhat, le):
    """Định dạng một cột, in đậm giá trị tốt nhất (so theo số đã làm tròn)."""
    dich = round(tot_nhat(cot), le)
    return [rf"\textbf{{{so(x, le)}}}" if round(x, le) == dich else so(x, le) for x in cot]


def doc(duong_dan):
    with open(duong_dan, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nhom(dong, *cot):
    kq = defaultdict(list)
    for r in dong:
        kq[r[cot[0]] if len(cot) == 1 else tuple(r[c] for c in cot)].append(r)
    return kq


def lay(dong, cot):
    return [float(r[cot]) for r in dong]


def phan_vi(gia_tri, q):
    """Phân vị nội suy tuyến tính, giống mặc định của numpy.percentile."""
    v = sorted(gia_tri)
    k = (len(v) - 1) * q / 100
    i = int(k)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def chi_so(dong):
    """Precision, recall, F1 cộng dồn trên mọi ảnh (micro)."""
    gt, pred, gt_hit, pred_hit = (sum(lay(dong, c)) for c in ("n_gt", "n_pred", "gt_hit", "pred_hit"))
    p, r = pred_hit / pred, gt_hit / gt
    return p, r, f1(p, r)


# ---------- Từng phần của báo cáo ----------
def du_lieu(repo):
    goc = repo / "data/PKU-Market-PCB"
    cap = doc(goc / "pairs_manifest.csv")
    ghi_so("ds-cap", len(cap))
    ghi_so("ds-bo", len({r["board_id"] for r in cap}))
    so_cap, so_loi, rong, cao = Counter(), Counter(), [], []
    for r in cap:
        so_cap[r["class_name"]] += 1
        for d in (goc / r["label_path"]).read_text(encoding="utf-8").splitlines():
            if d.strip():
                _, _, w, h, _ = map(int, d.split())
                so_loi[r["class_name"]] += 1
                rong.append(w)
                cao.append(h)
    ghi_so("ds-loi", sum(so_loi.values()))
    ghi_so("ds-rong", st.median(rong))
    ghi_so("ds-cao", st.median(cao))
    bang = [[ten, so(so_cap[k]), so(so_loi[k])] for k, ten in LOP.items()]
    bang.append([r"\midrule Tổng", so(sum(so_cap.values())), so(sum(so_loi.values()))])
    ghi_bang("du-lieu", bang)


def du_lieu_visa(repo, exp):
    rows = doc(repo / "data/VisA/visA_gt_stats.csv")
    pp = [r for r in doc(exp / "visa/domain_scale_per_pair_VisA.csv") if r["min_area"] == "20"]
    bang = []
    for sub in ("pcb1", "pcb2", "pcb3", "pcb4"):
        d = [r for r in rows if r["subset"] == sub]
        prs = [r for r in pp if r["class_name"] == sub]
        n_pair, n_gt = len(d), sum(int(r["n_objects"]) for r in d)
        fail = sum(r["align_ok"] in ("0", "False") for r in prs)
        for kh, v in (("cap", n_pair), ("gt", n_gt), ("fail", fail)):
            ghi_so(f"vds-{sub}-{kh}", v)
        bang.append([sub.upper(), so(n_pair), so(n_gt), so(fail)])
    n_pair, n_gt = len(rows), sum(int(r["n_objects"]) for r in rows)
    fail = sum(r["align_ok"] in ("0", "False") for r in pp)
    for kh, v in (("cap", n_pair), ("gt", n_gt), ("fail", fail)):
        ghi_so(f"vds-tong-{kh}", v)
    bang.append([r"\midrule \textbf{Tổng}", so(n_pair), so(n_gt), so(fail)])
    ghi_bang("visa-du-lieu", bang)


def chuyen_xam(exp):
    ten = {"gray_otsu": "Ảnh xám", "lab_b_otsu": "Kênh $b^*$", "lab_a_otsu": "Kênh $a^*$", "clahe_otsu": "Xám + CLAHE"}
    khoa = {"gray_otsu": "xam", "lab_b_otsu": "b", "lab_a_otsu": "a", "clahe_otsu": "clahe"}
    theo = nhom(doc(exp / "rgb2binary_results.csv"), "method")
    tb = {m: {c: st.fmean(lay(theo[m], c)) for c in
              ("time_ms", "otsu_eta", "foreground_ratio", "edge_retention", "illum_iou")} for m in ten}
    for m in ten:
        ghi_so(f"rgb-{khoa[m]}-tg", tb[m]["time_ms"], 2)
        ghi_so(f"rgb-{khoa[m]}-eta", tb[m]["otsu_eta"], 3)
        ghi_so(f"rgb-{khoa[m]}-nen", tb[m]["foreground_ratio"] * 100, 1)
        ghi_so(f"rgb-{khoa[m]}-bien", tb[m]["edge_retention"], 3)
        ghi_so(f"rgb-{khoa[m]}-iou", tb[m]["illum_iou"], 3)
    ghi_so("rgb-clahe-tang", (tb["clahe_otsu"]["edge_retention"] / tb["gray_otsu"]["edge_retention"] - 1) * 100)
    cot = lambda c: [tb[m][c] for m in ten]
    ghi_bang("chuyen-xam", zip(
        ten.values(), to_dam(cot("time_ms"), min, 2), to_dam(cot("otsu_eta"), max, 3),
        [so(x * 100, 1) for x in cot("foreground_ratio")],
        to_dam(cot("edge_retention"), max, 3), to_dam(cot("illum_iou"), max, 3)))


def bo_do(exp):
    theo = nhom(doc(exp / "per_pair.csv"), "detector")
    ten = ["ORB", "SIFT", "AKAZE"]
    kq = {}
    for t in ten:
        d, goc = theo[t], lay(theo[t], "corner_error")
        p, r, diem = chi_so(d)
        kq[t] = {"tg": st.fmean(lay(d, "time_total_ms")), "inlier": st.fmean(lay(d, "inlier_ratio")) * 100,
                 "chieu": st.fmean(lay(d, "reprojection_error")), "goc": st.median(goc), "p95": phan_vi(goc, 95),
                 "q1": sum(x > 1 for x in goc), "f1": diem, "p": p, "r": r}
        for c, le in (("tg", 1), ("inlier", 1), ("chieu", 3), ("goc", 3), ("p95", 3), ("q1", 0), ("f1", 4), ("p", 4), ("r", 4)):
            ghi_so(f"bd-{t.lower()}-{c}", kq[t][c], le)
    for t in ("SIFT", "AKAZE"):
        ghi_so(f"bd-{t.lower()}-lan", kq[t]["tg"] / kq["ORB"]["tg"], 1)
    ghi_so("bd-chenh-f1", kq["SIFT"]["f1"] - kq["ORB"]["f1"], 3)
    ghi_so("bd-goc-max", max(kq[t]["p95"] for t in ten), 3)
    orb = theo["ORB"]
    ghi_so("pipe-tb", st.fmean(lay(orb, "time_pipeline_ms")), 1)
    ghi_so("pipe-tv", st.median(lay(orb, "time_pipeline_ms")), 1)
    ghi_so("pipe-verify", st.fmean(lay(orb, "time_verify_ms")), 1)
    ghi_so("ncc-min", min(lay(orb, "ncc")), 4)
    ghi_so("ncc-tv", st.median(lay(orb, "ncc")), 4)
    cot = lambda c: [kq[t][c] for t in ten]
    ghi_bang("bo-do", zip(ten, to_dam(cot("tg"), min, 1), to_dam(cot("inlier"), max, 1), to_dam(cot("chieu"), min, 3),
                          to_dam(cot("goc"), min, 3), to_dam(cot("p95"), min, 3), to_dam(cot("q1"), min, 0),
                          to_dam(cot("f1"), max, 4)))


def max_features(exp):
    theo = nhom(doc(exp / "max_features_results.csv"), "max_features")
    bang, dat = [], ["n trungvi p95 thoigian"]
    for n in sorted(theo, key=int):
        d, goc = theo[n], lay(theo[n], "corner_error")
        tv, p95, tg = st.median(goc), phan_vi(goc, 95), st.median(lay(d, "time_total_ms"))
        q1, diem = sum(x > 1 for x in goc), chi_so(d)[2]
        for c, v, le in (("goc", tv, 3), ("p95", p95, 3), ("tg", tg, 1), ("q1", q1, 0), ("f1", diem, 4)):
            ghi_so(f"mf-{n}-{c}", v, le)
        ghi_so(f"mf-{n}-max", max(lay(d, "time_total_ms")) / 1000, 0)
        dong = [so(int(n)), so(tv, 3), so(p95, 3), so(q1), so(tg, 1), so(diem, 4)]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if n == "2000" else dong)
        dat.append(f"{n} {tv:.4f} {p95:.4f} {tg:.2f}")
    ghi_so("mf-5000-lan", st.median(lay(theo["5000"], "time_total_ms")) / st.median(lay(theo["2000"], "time_total_ms")), 1)
    ghi_bang("max-features", bang)
    ghi_file("max-features.dat", dat)


def kernel_gauss(exp):
    # Hệ số 1 chiều cố định của OpenCV khi sigma = 0 và k <= 7
    he_so = {1: [1], 3: [1 / 4, 1 / 2, 1 / 4], 5: [x / 16 for x in (1, 4, 6, 4, 1)],
             7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}
    theo = nhom(doc(exp / "blur_kernel_results.csv"), "condition", "kernel")
    bang, tg = [], []
    for k, w in he_so.items():
        sach, nhieu = theo["clean", str(k)], theo["noise", str(k)]
        net = min(1, sum(sorted(w)[-2:])) * 100
        con = sum(x * x for x in w) * 100
        snr = st.median(x for x in lay(nhieu, "snr") if x == x)
        f_sach, f_nhieu = chi_so(sach)[2], chi_so(nhieu)[2]
        tg.append(st.fmean(lay(sach, "time_blur_ms")))
        for c, v, le in (("sach", f_sach, 3), ("nhieu", f_nhieu, 3), ("snr", snr, 2), ("net", net, 1), ("con", con, 1)):
            ghi_so(f"kg-{k}-{c}", v, le)
        dong = [so(net, 1), so(con, 1), so(f_sach, 3), so(f_nhieu, 3), so(snr, 2)]
        if k == 3:
            dong = [rf"\textbf{{{x}}}" for x in dong]
        bang.append([rf"${k}\times{k}$"] + dong)
    ghi_so("kg-chenh-tg", max(tg) - min(tg), 1)
    ghi_bang("kernel", bang)


def phat_hien(exp):
    # --- Lưới tham số phát hiện (GT chưa chiếu) ---
    tom_tat = doc(exp / "detection_params_summary.csv")
    theo = {(r["condition"], r["config"]): r for r in tom_tat}
    dk = {"clean": "sach", "resample": "nan"}
    ghi_so("pd-so-cau-hinh", len({r["config"] for r in tom_tat}))
    ghi_so("pd-recall-min", min(lay(tom_tat, "recall")), 4)
    ghi_so("pd-gia-min", min(lay(tom_tat, "false_blobs_per_img")), 3)
    for c, k in dk.items():
        for ch, ten in ((CAU_HINH_CHOT, "chot"), (CAU_HINH_CU, "cu"),
                        ("floor20_open1_single_area10", "o1a10"),
                        ("floor20_open2_hyst0.5_area20", "hyst")):
            r = theo[c, ch]
            for cot, kh, le in (("precision", "p", 4), ("recall", "r", 4), ("f1", "f1", 4),
                                ("false_blobs_per_img", "gia", 3), ("pairs_all_missed", "sot", 0),
                                ("f1_iou30", "iou30", 3), ("f1_iou50", "iou50", 3)):
                ghi_so(f"pd-{ten}-{k}-{kh}", float(r[cot]), le)
            if ten in ("chot", "cu"):
                ghi_so(f"pd-{ten}-{k}-sodom", float(r["false_blobs_per_img"]) * int(r["pairs"]), 0)
        xep = sorted((r for r in tom_tat if r["condition"] == c), key=lambda r: -float(r["f1"]))
        ghi_so(f"pd-hang-{k}", [r["config"] for r in xep].index(CAU_HINH_CHOT) + 1)
        hon = [r for r in xep if float(r["f1"]) > float(theo[c, CAU_HINH_CHOT]["f1"])]
        ghi_so(f"pd-hon-{k}", len(hon))
    hon_sach = sorted((r for r in tom_tat if r["condition"] == "clean"),
                      key=lambda r: -float(r["f1"]))
    hon_sach = [r for r in hon_sach if float(r["f1"]) > float(theo["clean", CAU_HINH_CHOT]["f1"])]
    ghi_so("pd-hon-tong", len(hon_sach))
    ghi_so("pd-hon-tre", sum(float(r["hysteresis"]) > 0 for r in hon_sach))
    gia_nan = [float(theo["resample", r["config"]]["false_blobs_per_img"]) for r in hon_sach]
    ghi_so("pd-hon-tre-gia-min", min(gia_nan), 3)
    ghi_so("pd-hon-tre-gia-max", max(gia_nan), 3)
    ghi_so("pd-delta-f1-sach", float(theo["clean", CAU_HINH_CHOT]["f1"]) - float(theo["clean", CAU_HINH_CU]["f1"]), 3)
    ghi_so("pd-delta-f1-nan", float(theo["resample", CAU_HINH_CHOT]["f1"]) - float(theo["resample", CAU_HINH_CU]["f1"]), 3)

    chon = [(CAU_HINH_CU, "30, $3\\times3$, 20"), (CAU_HINH_CHOT, "20, $2\\times2$, 20"),
            ("floor20_open1_single_area10", "20, không, 10"),
            ("floor20_open2_hyst0.5_area20", "20, $2\\times2$, 20")]
    tre = {CAU_HINH_CU: "Không", CAU_HINH_CHOT: "Không",
           "floor20_open1_single_area10": "Không", "floor20_open2_hyst0.5_area20": "0,5"}
    bang = []
    for ch, ten in chon:
        dong = [ten, tre[ch]]
        for c in dk:
            r = theo[c, ch]
            dong += [so(float(r["precision"]), 4), so(float(r["recall"]), 4), so(float(r["f1"]), 4),
                     so(float(r["false_blobs_per_img"]), 3)]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if ch == CAU_HINH_CHOT else dong)
    ghi_bang("cau-hinh", bang)

    # --- Phễu sót của cấu hình cũ và chẩn đoán 8 ca ---
    buoc = {"opening": "mo", "ngưỡng": "nguong", "min_area": "dt"}
    dem = Counter((r["condition"], r["stage"]) for r in doc(exp / "detection_missed_diagnosis.csv"))
    for c, k in dk.items():
        for b, kh in buoc.items():
            ghi_so(f"sot-cu-{k}-{kh}", dem[c, b])
        ghi_so(f"sot-cu-{k}-tong", sum(dem[c, b] for b in buoc))

    # --- Kết quả đo lại với GT chiếu qua homography (D1) ---
    gt_proj = {r["condition"]: r for r in doc(exp / "gt_projection_summary.csv")}
    for c, k in dk.items():
        r = gt_proj[c]
        n_gt, n_pred = int(r["n_gt"]), int(r["n_pred"])
        for cot, kh in (("recall_touch5", "r"), ("recall_touch5_raw", "rraw"),
                        ("recall_center", "rcenter"), ("recall_iou10", "riou10"),
                        ("recall_iou50", "riou50")):
            ghi_so(f"gp-{k}-{kh}", float(r[cot]) / n_gt, 5)
        for cot, kh in (("precision_touch5", "p"), ("precision_touch5_raw", "praw"),
                        ("precision_center", "pcenter"), ("precision_iou10", "piou10"),
                        ("precision_iou50", "piou50")):
            ghi_so(f"gp-{k}-{kh}", float(r[cot]) / n_pred, 5)
        ghi_so(f"gp-{k}-missed", int(r["missed_center"]))
        ghi_so(f"gp-{k}-raw-missed", n_gt - int(r["recall_touch5_raw"]))
        ghi_so(f"gp-{k}-ngt", n_gt)
        ghi_so(f"gp-{k}-npred", n_pred)
        ghi_so(f"gp-{k}-tp", int(r["recall_touch5"]))
        ghi_so(f"gp-{k}-tpraw", int(r["recall_touch5_raw"]))
        ghi_so(f"gp-{k}-predhit", int(r["precision_touch5"]))
        ghi_so(f"gp-{k}-predhitraw", int(r["precision_touch5_raw"]))
        ghi_so(f"gp-{k}-tpcenter", int(r["recall_center"]))
        ghi_so(f"gp-{k}-tpiou10", int(r["recall_iou10"]))
        ghi_so(f"gp-{k}-tpiou50", int(r["recall_iou50"]))
        ghi_so(f"gp-{k}-cuu", int(r["recall_touch5"]) - int(r["recall_touch5_raw"]))
        r_k, p_k = float(r["recall_touch5"]) / n_gt, float(r["precision_touch5"]) / n_pred
        ghi_so(f"gp-{k}-f1", f1(p_k, r_k), 5)
        ghi_so(f"gp-{k}-fp", (n_pred - int(r["precision_touch5"])) / 693, 3)
    ghi_so("gp-cuu", int(gt_proj["clean"]["recall_touch5"]) - int(gt_proj["clean"]["recall_touch5_raw"]))

    gt = doc(exp / "gt_projection_per_gt.csv")
    by_cond = nhom(gt, "condition")
    sach = by_cond["clean"]
    ghi_so("gp-iou-tv", st.median(lay(sach, "best_iou")), 3)
    ghi_so("gp-iou-p90", phan_vi(lay(sach, "best_iou"), 90), 3)
    dist = [float(r["dist_center_px"]) for r in sach if r["dist_center_px"] != ""]
    ghi_so("gp-lech-tv", st.median(dist), 2)
    ghi_so("gp-lech-p90", phan_vi(dist, 90), 2)

    bang = []
    for lop, ten in LOP.items():
        dong = [ten]
        for c, k in dk.items():
            d = [r for r in by_cond[c] if r["class_name"] == lop]
            n = len(d)
            cham = sum(int(r["touch5_proj"]) for r in d)
            iou10 = sum(int(r["hit_iou10"]) for r in d)
            if c == "clean":
                ghi_so(f"canh-ngan-{lop}", st.median(min(float(r["gt_w"]), float(r["gt_h"])) for r in d), 1)
                ghi_so(f"gpc-{k}-{lop}-gt", n)
                ghi_so(f"gpc-{k}-{lop}-r", cham / n, 4)
                ghi_so(f"gpc-{k}-{lop}-iou10", iou10 / n, 4)
                ghi_so(f"gpc-{k}-{lop}-ioumed", st.median(lay(d, "best_iou")), 3)
            dong += [so(cham / n, 3), so(iou10 / n, 3)]
            if c == "clean":
                dong.insert(2, so(n))
                dong.append(so(st.median(lay(d, "best_iou")), 3))
        bang.append(dong)
    ghi_bang("theo-lop", bang)

    # Recall theo lớp trước/sau khi chốt tham số (GT chưa chiếu — cùng thước đo lần quét)
    cot_lop = {"Open_circuit": "recall_Open_circuit", "Short": "recall_Short",
               "Mouse_bite": "recall_Mouse_bite", "Spur": "recall_Spur",
               "Spurious_copper": "recall_Spurious_copper", "Missing_hole": "recall_Missing_hole"}
    dat = ["lop cu chot"]
    for lop, ten in LOP.items():
        cu = float(theo["clean", CAU_HINH_CU][cot_lop[lop]])
        ch = float(theo["clean", CAU_HINH_CHOT][cot_lop[lop]])
        ghi_so(f"rlop-{lop}-cu", cu, 4)
        ghi_so(f"rlop-{lop}-chot", ch, 4)
        dat.append(f"{{{ten}}} {cu:.4f} {ch:.4f}")
    ghi_file("recall-lop.dat", dat)

    # --- Bảng 8 ca sót (điều kiện clean, cấu hình chốt) ---
    chan_doan = [r for r in doc(exp / "detection_missed_diagnosis.csv") if r["condition"] == "clean"]
    # File d2_missed/diagnosis_8cases.csv là bản chẩn đoán chính thức của 8 ca sót
    sot8 = doc(exp / "d2_missed/diagnosis_8cases.csv")
    bang = []
    for r in sot8:
        nut = "min\\_area" if r["stage"] == "min_area" else "Ngưỡng Otsu"
        bang.append([r"\texttt{" + r["pair"].replace("_", r"\_") + "}", LOP[r["class_name"]],
                     f"{r['gt_w']}$\\times${r['gt_h']}", r["diff_max"], r["threshold"],
                     r["px_above_thr"], r["px_after_open"], r["largest_blob"], nut])
    ghi_bang("sot-8", bang)
    ghi_so("sot8-min-area", sum(r["stage"] == "min_area" for r in sot8))
    ghi_so("sot8-nguong", sum(r["stage"] != "min_area" for r in sot8))
    ghi_so("sot8-blob-min", min(int(r["largest_blob"]) for r in sot8 if r["stage"] == "min_area"))
    ghi_so("sot8-blob-max", max(int(r["largest_blob"]) for r in sot8 if r["stage"] == "min_area"))
    del chan_doan

    # --- Hai đòn bẩy: hysteresis và min_area (D2) ---
    hyst = {(r["condition"], r["config"]): r for r in doc(exp / "d2_missed/hysteresis_0.5_8pairs.csv")}
    bang = []
    for c, ten_c in (("clean", "Ảnh gốc"), ("resample", "Ảnh làm lệch")):
        for ch, ten_ch in (("floor20_open2_single_area20", "Chốt"), ("floor20_open2_hyst0.5_area20", "Hysteresis 0,5")):
            r = hyst[c, ch]
            dong = [ten_c, ten_ch, so(float(r["recall"]), 2), so(float(r["precision"]), 3), so(float(r["f1"]), 3)]
            bang.append(dong)
            ghi_so(f"d2-hyst-{dk[c]}-{ 'chot' if ch == 'floor20_open2_single_area20' else 'hyst'}-r", float(r["recall"]), 2)
            ghi_so(f"d2-hyst-{dk[c]}-{ 'chot' if ch == 'floor20_open2_single_area20' else 'hyst'}-p", float(r["precision"]), 3)
    ghi_bang("hyst", bang)

    area8 = {r["min_area"]: r for r in doc(exp / "d2_missed/sweep_min_area_8pairs.csv")}
    for a in ("20", "10", "5", "1"):
        ghi_so(f"d2-area-{a}-r", float(area8[a]["recall"]), 2)
    tran = {r["config"]: r for r in doc(exp / "d2_missed/ceiling_floor0_open1_area1.csv")}
    ghi_so("d2-tran-r", float(tran["floor0_open1_single_area1"]["recall"]), 2)

    # Quét min_area trên toàn bộ PKU (GT chiếu, tiêu chí tâm blob)
    pku = {r["min_area"]: r for r in doc(exp / "domain_scale_summary_PKU-Market-PCB.csv")}
    bang = []
    for a in ("20", "5", "1", "100", "500", "2000"):
        r = pku[a]
        for cot, kh, le in (("n_pred", "npred", 0), ("recall_center", "r", 4), ("precision_center", "p", 4),
                            ("f1_center", "f1", 4), ("recall_iou10", "riou10", 4),
                            ("false_blobs_per_img", "fp", 3)):
            ghi_so(f"pku-{a}-{kh}", float(r[cot]), le)
        dong = [so(int(a)), so(int(float(r["n_pred"]))), so(float(r["recall_center"]), 4),
                so(float(r["precision_center"]), 4), so(float(r["f1_center"]), 4),
                so(float(r["recall_iou10"]), 4), so(float(r["false_blobs_per_img"]), 3)]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if a == "20" else dong)
    ghi_bang("min-area", bang)

    # --- VisA-PCB: đối chứng ngoài miền (không tinh chỉnh) ---
    visa = doc(exp / "visa/gt_projection_summary.csv")[0]
    n_gt, n_pred = int(visa["n_gt"]), int(visa["n_pred"])
    for cot, kh in (("recall_touch5", "r"), ("recall_touch5_raw", "rraw"),
                    ("recall_center", "rcenter"), ("recall_iou10", "riou10"),
                    ("recall_iou50", "riou50")):
        ghi_so(f"visa-{kh}", float(visa[cot]) / n_gt, 5)
    for cot, kh in (("precision_touch5", "p"), ("precision_touch5_raw", "praw"),
                    ("precision_center", "pcenter"), ("precision_iou10", "piou10"),
                    ("precision_iou50", "piou50")):
        ghi_so(f"visa-{kh}", float(visa[cot]) / n_pred, 5)
    ghi_so("visa-ngt", n_gt)
    ghi_so("visa-npred", n_pred)
    ghi_so("visa-alignfail", int(visa["align_failed"]))
    ghi_so("visa-missed", int(visa["missed_center"]))
    ghi_so("visa-missedtouch", n_gt - int(visa["recall_touch5"]))
    ghi_so("visa-tp", int(visa["recall_touch5"]))
    ghi_so("visa-predhit", int(visa["precision_touch5"]))

    vg = doc(exp / "visa/gt_projection_per_gt.csv")
    vp = [r for r in doc(exp / "visa/domain_scale_per_pair_VisA.csv") if r["min_area"] == "20"]
    bang = []
    for sub in ("pcb1", "pcb2", "pcb3", "pcb4"):
        d = [r for r in vg if r["class_name"] == sub]
        prs = [r for r in vp if r["class_name"] == sub]
        n, npred = len(d), sum(int(float(r["n_pred"])) for r in prs)
        fail = sum(r["align_ok"] in ("0", "False") for r in prs)
        cham = sum(int(r["touch5_proj"]) for r in d)
        tam = sum(int(r["center_in_gt"]) for r in d)
        iou10 = sum(int(r["hit_iou10"]) for r in d)
        predhit = sum(float(r["pred_touch5"]) for r in prs)
        nopred = sum(r["best_pred"] in ("-1", "") for r in d)
        for kh, v, le in (("pairs", len(prs), 0), ("gt", n, 0), ("npred", npred, 0), ("fail", fail, 0),
                          ("r", cham / n, 3), ("rcenter", tam / n, 3), ("riou10", iou10 / n, 3),
                          ("missed", n - cham, 0), ("p", predhit / npred, 4), ("nopred", nopred, 0),
                          ("blob", npred / max(len(prs), 1), 0)):
            ghi_so(f"vis-{sub}-{kh}", v, le)
        if sub == "pcb4":
            ghi_so("vis-pcb4-ioumed", st.median(lay(d, "best_iou")), 3)
        bang.append([sub.upper(), so(len(prs)), so(n), so(npred), so(fail), so(cham / n, 3),
                     so(tam / n, 3), so(iou10 / n, 3)])
    tot = [sum(int(r["touch5_proj"]) for r in vg), sum(int(r["center_in_gt"]) for r in vg),
           sum(int(r["hit_iou10"]) for r in vg)]
    for kh, v in (("pairs", 400), ("gt", n_gt), ("npred", n_pred), ("fail", int(visa["align_failed"])),
                  ("r", tot[0] / n_gt), ("rcenter", tot[1] / n_gt), ("riou10", tot[2] / n_gt), ("missed", n_gt - tot[0])):
        ghi_so(f"vis-tong-{kh}", v, 3 if kh in ("r", "rcenter", "riou10") else 0)
    bang.append([r"\midrule \textbf{Tổng}", so(400), so(n_gt), so(n_pred), so(int(visa["align_failed"])),
                 rf"\textbf{{{so(tot[0] / n_gt, 3)}}}", rf"\textbf{{{so(tot[1] / n_gt, 3)}}}",
                 rf"\textbf{{{so(tot[2] / n_gt, 3)}}}"])
    ghi_bang("visa", bang)

    vs = {r["min_area"]: r for r in doc(exp / "visa/domain_scale_summary_VisA.csv")}
    ghi_so("visa-blob", float(vs["20"]["false_blobs_per_img"]), 1)
    for a, r in vs.items():
        for cot, kh in (("recall_center", "r"), ("precision_center", "p"), ("f1_center", "f1"),
                        ("false_blobs_per_img", "fp"), ("recall_touch5", "rt"), ("precision_touch5", "pt")):
            ghi_so(f"vis-s-{a}-{kh}", float(r[cot]), 3 if kh == "fp" else 4)
    ghi_so("vis-s-700-npred", int(float(vs["700"]["n_pred"])))
    bang = []
    for a in ("20", "100", "500"):
        rp, rv = pku[a], vs[a]
        dong = [so(int(a)),
                so(float(rp["recall_center"]), 4), so(float(rp["precision_center"]), 4), so(float(rp["f1_center"]), 4),
                so(float(rv["recall_center"]), 4), so(float(rv["precision_center"]), 4), so(float(rv["f1_center"]), 4),
                so(float(rv["false_blobs_per_img"]), 1)]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if a == "20" else dong)
    ghi_bang("visa-scale", bang)

    # --- Demo VisA: 8 cặp ---
    sel = doc(exp / "visa_demo/selection.csv")
    for r in sel:
        k, ten = r["pair"].replace("_", "-"), r["pair"]
        ghi_so(f"demo-{k}-npred", int(r["n_pred"]), 0)
        ghi_so(f"demo-{k}-ngt", int(r["n_gt"]), 0)
        ghi_so(f"demo-{k}-gtcenter", int(r["gt_center"]), 0)
        ghi_so(f"demo-{k}-ncc", float(r["ncc"]), 4)
        ghi_so(f"demo-{k}-verified", int(r["verified"]), 0)
    ghi_so("demo-verified", sum(int(r["verified"]) for r in sel), 0)
    ghi_so("demo-so-cap", len(sel), 0)


def main():
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "experiments").is_dir():
        sys.exit(__doc__)
    repo = Path(sys.argv[1])
    exp = repo / "experiments"
    DATA.mkdir(exist_ok=True)
    du_lieu(repo)
    du_lieu_visa(repo, exp)
    for phan in (chuyen_xam, bo_do, max_features, kernel_gauss, phat_hien):
        phan(exp)
    ghi_file("so-lieu.tex", [rf"\DatSoLieu{{{k}}}{{{v}}}" for k, v in so_lieu.items()])
    print(f"Đã ghi {len(so_lieu)} số và {len(list(DATA.glob('bang-*.tex')))} bảng vào {DATA}")


if __name__ == "__main__":
    main()
