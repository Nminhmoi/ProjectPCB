#!/usr/bin/env python3
"""Sinh số liệu của báo cáo từ các file CSV trong repo ProjectPCB.

    python3 scripts/tao_so_lieu.py <thư mục repo ProjectPCB>

Kết quả ghi vào data/:
    so-lieu.tex   từng số, dùng trong bài bằng \\SoLieu{khóa}
    bang-*.tex    các dòng của bảng, dùng bằng \\DongBang{tên}
    *.dat         dữ liệu cho biểu đồ pgfplots
    ma-tran-*.tex các ô của ma trận nhầm lẫn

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

# Ma trận nhầm lẫn chỉ được repo lưu dưới dạng ảnh (experiments/charts/**/confusion_matrix.png)
# nên phải chép tay. Hàm `phan_loai` kiểm tra lại bằng F1 từng lớp trong CSV.
THU_TU_MA_TRAN = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]
MA_TRAN_6 = [
    [489, 1, 5, 2, 0, 0],
    [0, 483, 14, 0, 0, 0],
    [2, 35, 460, 0, 0, 0],
    [0, 0, 0, 506, 26, 3],
    [0, 2, 0, 34, 441, 15],
    [0, 0, 0, 16, 40, 450],
]
MA_TRAN_7 = [
    [490, 1, 5, 1, 0, 0, 0],
    [0, 479, 18, 0, 0, 0, 0],
    [0, 33, 464, 0, 0, 0, 0],
    [1, 0, 0, 502, 29, 3, 0],
    [0, 2, 0, 28, 448, 14, 0],
    [0, 0, 0, 15, 41, 450, 0],
    [3, 12, 7, 12, 14, 6, 0],
]

so_lieu = {}


# ---------- Tiện ích ----------
def so(gia_tri, le=0):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn.

    Làm tròn nửa lên trên biểu diễn thập phân, để 0.9355 trong CSV thành 0,936.
    """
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
    theo = nhom(doc(exp / "per_pair.csv") + doc(exp / "akaze/per_pair.csv"), "detector")
    ten = ["ORB", "SIFT", "AKAZE"]
    kq = {}
    for t in ten:
        d, goc = theo[t], lay(theo[t], "corner_error")
        kq[t] = {"tg": st.fmean(lay(d, "time_total_ms")), "inlier": st.fmean(lay(d, "inlier_ratio")) * 100,
                 "chieu": st.fmean(lay(d, "reprojection_error")), "goc": st.median(goc), "p95": phan_vi(goc, 95),
                 "q1": sum(x > 1 for x in goc), "f1": chi_so(d)[2]}
        for c, le in (("tg", 1), ("inlier", 1), ("chieu", 3), ("goc", 3), ("p95", 3), ("q1", 0), ("f1", 4)):
            ghi_so(f"bd-{t.lower()}-{c}", kq[t][c], le)
    for t in ("SIFT", "AKAZE"):
        ghi_so(f"bd-{t.lower()}-lan", kq[t]["tg"] / kq["ORB"]["tg"], 1)
    ghi_so("bd-chenh-f1", kq["SIFT"]["f1"] - kq["ORB"]["f1"], 3)
    ghi_so("bd-goc-max", max(lay(theo["ORB"], "corner_error")), 1)
    ghi_so("pipe-tb", st.fmean(lay(theo["ORB"], "time_pipeline_ms")), 1)
    ghi_so("pipe-tv", st.median(lay(theo["ORB"], "time_pipeline_ms")), 1)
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
        net = min(1, sum(sorted(w)[-2:])) * 100      # nét rộng 2 px: tổng hai hệ số lớn nhất
        con = sum(x * x for x in w) * 100            # căn tổng bình phương của kernel 2 chiều tách được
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
    tom_tat = doc(exp / "detection_params_summary.csv")
    theo = {(r["condition"], r["config"]): r for r in tom_tat}
    dk = {"clean": "sach", "resample": "nan"}
    ghi_so("pd-so-cau-hinh", len({r["config"] for r in tom_tat}))
    ghi_so("pd-recall-min", min(lay(tom_tat, "recall")), 4)
    ghi_so("pd-gia-min", min(lay(tom_tat, "false_blobs_per_img")), 4)
    for c, k in dk.items():
        for ch, ten in ((CAU_HINH_CHOT, "chot"), (CAU_HINH_CU, "cu")):
            r = theo[c, ch]
            for cot, kh, le in (("precision", "p", 4), ("recall", "r", 4), ("f1", "f1", 4), ("false_blobs_per_img", "gia", 3),
                                ("pairs_all_missed", "sot", 0), ("f1_iou30", "iou30", 3), ("f1_iou50", "iou50", 3)):
                ghi_so(f"pd-{ten}-{k}-{kh}", float(r[cot]), le)
            ghi_so(f"pd-{ten}-{k}-sodom", float(r["false_blobs_per_img"]) * int(r["pairs"]))
        xep = sorted((r for r in tom_tat if r["condition"] == c), key=lambda r: -float(r["f1"]))
        ghi_so(f"pd-hang-{k}", [r["config"] for r in xep].index(CAU_HINH_CHOT) + 1)

    # Các cấu hình có F1 trên ảnh gốc cao hơn cấu hình được chọn
    hon = [ch for (c, ch), r in theo.items()
           if c == "clean" and float(r["f1"]) > float(theo["clean", CAU_HINH_CHOT]["f1"])]
    tre = [ch for ch in hon if "hyst" in ch]
    gia = [float(theo["resample", ch]["false_blobs_per_img"]) for ch in tre]
    hon_ca_hai = [ch for ch in hon if float(theo["resample", ch]["f1"]) > float(theo["resample", CAU_HINH_CHOT]["f1"])]
    if hon_ca_hai != ["floor20_open1_single_area10"]:
        sys.exit(f"Phần nhận xét về cấu hình ở Mục 3.6 không còn đúng: {hon_ca_hai}")
    ghi_so("pd-hon-tong", len(hon))
    ghi_so("pd-hon-tre", len(tre))
    ghi_so("pd-hon-tre-gia-min", min(gia), 3)
    ghi_so("pd-hon-tre-gia-max", max(gia), 3)

    chon = [(CAU_HINH_CU, "30, $3\\times3$, 20", "Không"), (CAU_HINH_CHOT, "20, $2\\times2$, 20", "Không"),
            ("floor20_open1_single_area10", "20, không, 10", "Không"),
            ("floor20_open1_hyst0.5_area20", "20, không, 20", "0,5")]
    bang = []
    for ch, ten, tre in chon:
        dong = [ten, tre]
        for c in dk:
            r = theo[c, ch]
            dong += [so(float(r["precision"]), 4), so(float(r["recall"]), 4), so(float(r["f1"]), 4),
                     so(float(r["false_blobs_per_img"]), 3)]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if ch == CAU_HINH_CHOT else dong)
    ghi_bang("cau-hinh", bang)

    chi_tiet = [r for r in doc(exp / "detection_params_per_pair.csv") if r["config"] == CAU_HINH_CHOT]
    theo_lop = nhom(chi_tiet, "condition", "class_name")
    bang, dat = [], ["lop cu chot"]
    for lop, ten in LOP.items():
        dong = [ten]
        for c in dk:
            p, r, d = chi_so(theo_lop[c, lop])
            dong += [so(p, 3), so(r, 3), so(d, 3)]
            ghi_so(f"pd-{dk[c]}-{lop}-f1", d, 3)
        bang.append(dong)
        dat.append(f"{{{ten}}} {theo['clean', CAU_HINH_CU]['recall_' + lop]} {theo['clean', CAU_HINH_CHOT]['recall_' + lop]}")
    ghi_bang("theo-lop", bang)
    ghi_file("recall-lop.dat", dat)
    sach = [r for r in chi_tiet if r["condition"] == "clean"]
    ghi_so("ncc-min", min(lay(sach, "align_ncc")), 4)
    ghi_so("ncc-tv", st.median(lay(sach, "align_ncc")), 4)

    buoc = {"opening": "mo", "ngưỡng": "nguong", "min_area": "dt"}
    dem = Counter((r["condition"], r["stage"]) for r in doc(exp / "detection_missed_diagnosis.csv"))
    for c, k in dk.items():
        for b, kh in buoc.items():
            ghi_so(f"sot-{k}-{kh}", dem[c, b])
        ghi_so(f"sot-{k}-tong", sum(dem[c, b] for b in buoc))


def diem_ma_tran(m):
    kq = []
    for i in range(len(m)):
        dung, that, doan = m[i][i], sum(m[i]), sum(h[i] for h in m)
        p, r = (dung / doan if doan else 0.0), dung / that
        kq.append((that, p, r, f1(p, r)))
    return kq


def phan_loai(exp):
    mau = doc(exp / "classifier_dataset.csv")
    dem = Counter(r["label"] for r in mau)
    ghi_so("pl-tong", len(mau))
    ghi_so("pl-nen", dem["background"])
    ghi_so("pl-khop", len(mau) - dem["background"])
    for l in LOP:
        ghi_so(f"canh-ngan-{l}", st.median(min(int(r["w"]), int(r["h"])) for r in mau if r["label"] == l))
    ghi_so("pl-nen-pt", dem["background"] / len(mau) * 100, 1)

    csv6 = {r["config"]: r for r in doc(exp / "classify_results_6cls.csv")}
    csv7 = {r["config"]: r for r in doc(exp / "classify_results.csv")}
    ten = {"SVM_C1": "SVM, $C=1$", "SVM_C10": "SVM, $C=10$", "SVM_C100": "SVM, $C=100$",
           "RF_depth12": "RF, độ sâu 12", "RF_depth20": "RF, độ sâu 20"}
    bang = []
    for ch, t in ten.items():
        a, b = csv6[ch], csv7[ch]
        dong = [t] + [so(float(x), 3) for x in (a["macro_f1"], a["accuracy"], b["macro_f1"], b["accuracy"])]
        bang.append([rf"\textbf{{{x}}}" for x in dong] if ch == "RF_depth20" else dong)
    ghi_bang("mo-hinh", bang)
    for k, kh in (("RF_depth20", "rf"), ("SVM_C100", "svm")):
        for so_lop, nguon in ((6, csv6), (7, csv7)):
            ghi_so(f"pl{so_lop}-{kh}-f1", float(nguon[k]["macro_f1"]), 3)
            ghi_so(f"pl{so_lop}-{kh}-acc", float(nguon[k]["accuracy"]), 3)
            ghi_so(f"pl{so_lop}-{kh}-std", float(nguon[k]["fold_std"]), 3)

    # Ma trận chép tay phải khớp F1 và số mẫu trong CSV
    for m, nguon, lop in ((MA_TRAN_6, csv6, THU_TU_MA_TRAN), (MA_TRAN_7, csv7, THU_TU_MA_TRAN + ["background"])):
        for l, (that, _, _, diem) in zip(lop, diem_ma_tran(m)):
            trong_csv = float(nguon["RF_depth20"][f"{l}_f1"])
            if abs(diem - trong_csv) > 6e-5 or that != dem[l]:
                sys.exit(f"Ma trận nhầm lẫn lệch CSV ở lớp {l}: {diem:.5f} và {trong_csv}, {that} và {dem[l]}")

    bang = []
    for l, (that, p, r, d) in zip(THU_TU_MA_TRAN, diem_ma_tran(MA_TRAN_6)):
        bang.append([LOP[l], so(that), so(p, 3), so(r, 3), so(d, 3)])
        ghi_so(f"pl6-{l}-f1", d, 3)
    bang.append([r"\midrule Trung bình (macro)", so(sum(map(sum, MA_TRAN_6)))]
                + [so(st.fmean(x[i] for x in diem_ma_tran(MA_TRAN_6)), 3) for i in (1, 2, 3)])
    ghi_bang("phan-loai", bang)
    ghi_file("ma-tran-6.tex", [rf"\OMaTran{{{i + 1}}}{{{j + 1}}}{{{v}}}{{{round(100 * v / sum(h))}}}"
                               for i, h in enumerate(MA_TRAN_6) for j, v in enumerate(h)])
    vt = {l: i for i, l in enumerate(THU_TU_MA_TRAN)}
    for a, b in (("Spur", "Short"), ("Spurious_copper", "Spur"), ("Open_circuit", "Mouse_bite")):
        ghi_so(f"nham-{a}-{b}", MA_TRAN_6[vt[a]][vt[b]])
        ghi_so(f"nham-{b}-{a}", MA_TRAN_6[vt[b]][vt[a]])

    # Gamma mà exp_classify.py đã dùng: 1 / (số đặc trưng * phương sai dữ liệu CHƯA chuẩn hóa)
    dac_trung = list(mau[0])[9:]
    gamma = 1 / (len(dac_trung) * st.pvariance([float(r[c]) for r in mau for c in dac_trung]))
    ghi_so("gamma-dung", gamma * 1e6, 1)
    ghi_so("gamma-chuan", 1 / len(dac_trung), 3)


def main():
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "experiments").is_dir():
        sys.exit(__doc__)
    repo = Path(sys.argv[1])
    exp = repo / "experiments"
    DATA.mkdir(exist_ok=True)
    du_lieu(repo)
    for phan in (chuyen_xam, bo_do, max_features, kernel_gauss, phat_hien, phan_loai):
        phan(exp)
    ghi_file("so-lieu.tex", [rf"\DatSoLieu{{{k}}}{{{v}}}" for k, v in so_lieu.items()])
    print(f"Đã ghi {len(so_lieu)} số và {len(list(DATA.glob('bang-*.tex')))} bảng vào {DATA}")


if __name__ == "__main__":
    main()
