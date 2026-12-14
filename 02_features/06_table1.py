#!/usr/bin/env python3
"""Flowchart chọn mẫu + Table 1 (đặc điểm theo nhóm) từ qc_final.tsv và bảng lâm sàng ADNIMERGE2. Chỉ đọc bảng.

Cách dùng:
  source config/model_env.sh && $MODEL_PY 02_features/06_table1.py [--query pass_all] [--out main]

Nguồn:
  qc/qc_final.tsv                       (02_features/03_qc_final.py) — mọi subject, cờ QC, exclusion_reason
  tables/adnimerge2/{MMSE,CDR,APOERES,MOCA}.tsv  — xuất từ ADNIMERGE2.tar.gz (.rda) bằng Rscript, lệnh:
      tar xzf tables/ADNIMERGE2.tar.gz -C tables/adnimerge2 ADNIMERGE2/data/{MMSE,CDR,APOERES,MOCA}.rda
      Rscript -e 'for (n in c("MMSE","CDR","APOERES","MOCA")) {e<-new.env(); load(sprintf(
        "ADNIMERGE2/data/%s.rda",n), envir=e); write.table(as.data.frame(get(ls(e)[1], envir=e)),
        sprintf("%s.tsv",n), sep="\\t", row.names=FALSE, quote=FALSE, na="")}'   (chạy trong tables/adnimerge2)
Điểm lâm sàng: lần khám gần ngày chụp BOLD nhất, |chênh| ≤ 180 ngày (cùng cửa sổ với chẩn đoán lúc chụp).
APOE ε4: mang ≥ 1 alen 4 (GENOTYPE "x/4"). Thiếu ~100 người (chủ yếu ADNI4: chưa có genotype trong APOERES lẫn
ADSL; RMT_APOERES chỉ có mã ADNIOnlineID, không nối được RID) → báo n thật trong bảng.

Đầu ra $WORK/tables/report/<out>/:
  flowchart.tsv   số subject còn lại sau từng bước, theo nhóm (bước = lý do loại đầu tiên trong qc_final)
  table1.tsv      Table 1 dạng in được (mean ± SD / n (%), p: Kruskal–Wallis cho biến liên tục, χ² cho phân loại)
  table1_long.tsv giá trị số (để vẽ/kiểm tra)
  clinical.tsv    điểm lâm sàng ghép cho từng subject trong mẫu (kèm số ngày chênh)
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
GROUPS = ["cn", "mci", "ad"]
LABEL = {"cn": "CN", "mci": "MCI", "ad": "AD"}
FLAGS = ["dx_ok", "base_ok", "covars_ok", "motion_ok", "coverage_ok", "pass_fmri", "pass_smri", "pass_all",
         "mind_done", "euler_exclude", "euler_review", "pass_240s", "pass_5min"]
# Bước flowchart theo thứ tự lý do loại (khớp quy tắc 03_qc_final.py); regex trên lý do đầu tiên
STEPS = [
    ("Không đạt chọn ảnh (thiếu T1/BOLD qua MRIQC, BOLD < 4.5 phút)", r"^selection"),
    ("Loại sau đối chiếu lần khám", r"^review_excluded"),
    ("Không có chẩn đoán ≤ 180 ngày / khác nhãn", r"^(?:no_dx|dx_)"),
    ("Thiếu tuổi/giới", r"^covars"),
    ("fMRIPrep / XCP-D lỗi", r"^(?:fmriprep_failed|xcpd_failed|xcpd_excluded)"),
    ("Chuyển động (> 30% frame cắt hoặc < 180 s sạch)", r"^motion"),
    ("Thiếu parcel (coverage ≤ 0.5)", r"^missing_parcels"),
    ("sMRI: MIND lỗi / bề mặt hỏng (Euler)", r"^(?:mind|euler)"),
]


def to_bool(s):
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def nearest(tab, date_col, value_cols, subj, window=180):
    """Ghép lần khám gần bold_date nhất (≤ window ngày) theo RID."""
    t = tab[["RID", date_col] + value_cols].dropna(subset=value_cols, how="all").copy()
    t["d"] = pd.to_datetime(t[date_col], errors="coerce")
    t = t.dropna(subset=["d"])
    s = subj[["participant_id", "rid", "bold_date"]].copy()
    s["b"] = pd.to_datetime(s.bold_date, errors="coerce")
    m = s.merge(t, left_on="rid", right_on="RID", how="left")
    m["gap"] = (m.d - m.b).dt.days
    m = m[m.gap.abs() <= window]
    m = m.loc[m.groupby("participant_id").gap.apply(lambda g: g.abs().idxmin())]
    return m.set_index("participant_id")[value_cols + ["gap"]]


def fmt_cont(x, dec=1):
    x = pd.Series(x).dropna()
    return f"{x.mean():.{dec}f} ± {x.std():.{dec}f}" + (f" (n={len(x)})" if len(x) else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="pass_all", help="mẫu cuối (pandas query trên qc_final, như 05_build_dataset)")
    ap.add_argument("--out", default="main")
    ap.add_argument("--window", type=int, default=180)
    a = ap.parse_args()
    out = WORK / "tables/report" / a.out
    out.mkdir(parents=True, exist_ok=True)

    q = pd.read_csv(WORK / "qc/qc_final.tsv", sep="\t", na_values=["n/a"], keep_default_na=False)
    for c in FLAGS:
        if c in q:
            q[c] = to_bool(q[c])
    q = q[q.group.isin(GROUPS)]

    # ---------------- flowchart
    reason = q.exclusion_reason.fillna("").astype(str).str.split(";").str[0].str.strip()
    flow = [{"step": "BIDS (đã tải, đã gộp)", **{LABEL[g]: int((q.group == g).sum()) for g in GROUPS}}]
    remain = pd.Series(True, index=q.index)
    for name, rx in STEPS:
        hit = remain & reason.str.contains(rx, regex=True)
        remain &= ~hit
        flow.append({"step": f"− {name}", **{LABEL[g]: -int((hit & (q.group == g)).sum()) for g in GROUPS}})
    pend = remain & (reason == "pending")
    if pend.any():
        remain &= ~pend
        flow.append({"step": "− Chưa xử lý xong (pending)", **{LABEL[g]: -int((pend & (q.group == g)).sum())
                                                                for g in GROUPS}})
    final = q.query(a.query)
    unexplained = remain & ~q.index.isin(final.index)
    if unexplained.any():
        flow.append({"step": "− Lý do khác", **{LABEL[g]: -int((unexplained & (q.group == g)).sum())
                                                 for g in GROUPS}})
    flow.append({"step": f"Mẫu cuối ({a.query})", **{LABEL[g]: int((final.group == g).sum()) for g in GROUPS}})
    fl = pd.DataFrame(flow)
    fl["Tổng"] = fl[[LABEL[g] for g in GROUPS]].sum(1)
    fl.to_csv(out / "flowchart.tsv", sep="\t", index=False)
    chk = fl.iloc[0, 1:4].astype(int) + fl.iloc[1:-1, 1:4].astype(int).sum() - fl.iloc[-1, 1:4].astype(int)
    if (chk != 0).any():
        print(f"CẢNH BÁO: flowchart không khớp {chk.to_dict()}")

    # ---------------- lâm sàng
    tb = WORK / "tables/adnimerge2"
    s = final.copy()
    clin = []
    if (tb / "MMSE.tsv").exists():
        mm = nearest(pd.read_csv(tb / "MMSE.tsv", sep="\t", low_memory=False), "VISDATE", ["MMSCORE"], s, a.window)
        clin.append(mm.rename(columns={"MMSCORE": "mmse", "gap": "mmse_gap_d"}))
        cd = nearest(pd.read_csv(tb / "CDR.tsv", sep="\t", low_memory=False), "VISDATE", ["CDGLOBAL", "CDRSB"], s,
                     a.window)
        clin.append(cd.rename(columns={"CDGLOBAL": "cdr_global", "CDRSB": "cdr_sb", "gap": "cdr_gap_d"}))
        mo = nearest(pd.read_csv(tb / "MOCA.tsv", sep="\t", low_memory=False), "VISDATE", ["MOCA"], s, a.window)
        clin.append(mo.rename(columns={"MOCA": "moca", "gap": "moca_gap_d"}))
        ap_ = pd.read_csv(tb / "APOERES.tsv", sep="\t", low_memory=False).dropna(subset=["GENOTYPE"])
        ap_ = ap_.drop_duplicates("RID", keep="last").set_index("RID").GENOTYPE
        s["apoe"] = s.rid.map(ap_)
    else:
        print(f"Không thấy {tb}/MMSE.tsv — bỏ qua điểm lâm sàng (xem docstring để xuất từ ADNIMERGE2)")
    s = s.set_index("participant_id").join(clin) if clin else s.set_index("participant_id")
    if "apoe" in s:
        s["apoe4"] = s.apoe.map(lambda v: np.nan if pd.isna(v) else float("4" in str(v)))
    s["scan_min"] = s.n_volumes * s.tr / 60
    s["female"] = (s.sex == "F").astype(float)
    s.reset_index().to_csv(out / "clinical.tsv", sep="\t", index=False, na_rep="n/a", float_format="%.4g")

    # ---------------- Table 1
    cont = [("Tuổi (năm)", "age", 1), ("Học vấn (năm)", "education_y", 1), ("MMSE", "mmse", 1),
            ("MoCA", "moca", 1), ("CDR-SB", "cdr_sb", 2), ("Thời lượng BOLD (phút)", "scan_min", 1),
            ("Thời gian sạch (s)", "clean_s", 0), ("Tỉ lệ frame bị cắt", "frac_censored", 3),
            ("Mean FD (mm)", "mean_fd", 3)]
    cat = [("Nữ", "female"), ("APOE ε4 (≥ 1 alen)", "apoe4")]
    multi = [("Hãng máy", "manufacturer"), ("Phase ADNI", "phase"), ("Protocol", "protocol"),
             ("CDR toàn cục", "cdr_global")]
    rows, long = [], []
    gs = [s[s.group == g] for g in GROUPS]
    rows.append({"Biến": "n", **{LABEL[g]: str(len(d)) for g, d in zip(GROUPS, gs)}, "p": ""})
    for name, col, dec in cont:
        if col not in s or s[col].notna().sum() == 0:
            continue
        vals = [d[col].dropna() for d in gs]
        p = kruskal(*vals).pvalue if all(len(v) > 1 for v in vals) and pd.concat(vals).nunique() > 1 else np.nan
        rows.append({"Biến": name, **{LABEL[g]: fmt_cont(v, dec) for g, v in zip(GROUPS, vals)},
                     "p": f"{p:.3g}" if pd.notna(p) else ""})
        long += [{"var": col, "group": g, "n": len(v), "mean": v.mean(), "sd": v.std(), "median": v.median()}
                 for g, v in zip(GROUPS, vals)]
    for name, col in cat:
        if col not in s or s[col].notna().sum() == 0:
            continue
        tab = pd.crosstab(s.group, s[col]).reindex(GROUPS).fillna(0)
        p = chi2_contingency(tab)[1] if tab.shape[1] == 2 and (tab.sum(0) > 0).all() else np.nan
        cells = {}
        for g, d in zip(GROUPS, gs):
            v = d[col].dropna()
            cells[LABEL[g]] = f"{int(v.sum())} ({100 * v.mean():.0f}%)" + (
                f" (n={len(v)})" if len(v) < len(d) else "")
        rows.append({"Biến": name, **cells, "p": f"{p:.3g}" if pd.notna(p) else ""})
    for name, col in multi:
        if col not in s or s[col].notna().sum() == 0:
            continue
        sv = s[s[col].notna()]
        tab = pd.crosstab(sv[col].astype(str), sv.group).reindex(columns=GROUPS).fillna(0).astype(int)
        p = chi2_contingency(tab.T)[1] if tab.shape[0] > 1 else np.nan
        rows.append({"Biến": name, **{LABEL[g]: "" for g in GROUPS}, "p": f"{p:.3g}" if pd.notna(p) else ""})
        for lev, r in tab.iterrows():
            rows.append({"Biến": f"   {lev}", **{LABEL[g]: f"{r[g]} ({100 * r[g] / max(1, tab[g].sum()):.0f}%)"
                                                  for g in GROUPS}, "p": ""})
    t1 = pd.DataFrame(rows)
    t1.to_csv(out / "table1.tsv", sep="\t", index=False)
    pd.DataFrame(long).to_csv(out / "table1_long.tsv", sep="\t", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_colwidth", 40, "display.max_rows", 100):
        print(fl.to_string(index=False))
        print()
        print(t1.to_string(index=False))
    miss = {c: int(s[c].isna().sum()) for c in ["mmse", "cdr_sb", "moca", "apoe4"] if c in s}
    print(f"\nThiếu điểm lâm sàng trong ±{a.window} ngày: {miss}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
