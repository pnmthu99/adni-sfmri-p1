#!/usr/bin/env python3
"""Gom features của các subject được chọn (theo cờ trong qc/qc_final.tsv) thành 1 file dataset cho model.

Bảng QC (qc_final.tsv, chạy 03_qc_final.py trước) là nguồn DUY NHẤT quyết định ai được dùng; script này
không loại thêm ai ngoài bộ lọc. Đổi tiêu chí = chạy lại với --query khác, không sửa bảng QC.

Cách dùng:
  python3 02_features/05_build_dataset.py                       # mặc định: pass_all, cả 3 nhóm → main
  python3 02_features/05_build_dataset.py --name cn_only --groups cn
  python3 02_features/05_build_dataset.py --name miss2 \\
      --query "base_ok & motion_ok & pass_smri & n_missing_parcels <= 2"   # quy tắc dự phòng parcel thiếu
  Trong --query: cờ True/False (pending = False), cột số dùng so sánh bình thường (pandas DataFrame.query).

Đầu ra ($WORK/datasets/<name>/):
  subjects.tsv  1 dòng/subject theo đúng thứ tự mảng: nhãn, covariate, motion, protocol… (cột từ qc_final)
  fc.npy        n×200×200 float32  Pearson r (chưa Fisher z), đường chéo NaN, parcel thiếu NaN
  mind.npy      n×200×200 float32  MIND, đường chéo NaN
  alff.npy      n×200 float32;  reho.npy  n×200 float32
  meta.json     ngày tạo, query, nhóm, số subject theo nhóm, git commit, mtime qc_final, đường dẫn atlas
Atlas dùng chung (không nhân theo subject): $WORK/features/atlas/ (04_atlas_distance.py).
"""
import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
FEAT = WORK / "features"
QC = WORK / "qc/qc_final.tsv"
FLAGS = ["dx_ok", "base_ok", "covars_ok", "motion_ok", "coverage_ok", "pass_fmri", "pass_smri", "pass_all",
         "mind_done", "euler_review", "euler_exclude", "t1_same_day", "pass_240s", "pass_5min"]
KEEP = ["participant_id", "group", "rid", "age", "sex", "education_y", "phase", "protocol", "manufacturer", "tr",
        "stc_applied", "sdc", "bold_date", "dx_at_scan", "n_volumes", "n_retained", "frac_censored", "clean_s",
        "mean_fd", "mean_fd_post_censoring", "n_missing_parcels", "missing_parcels", "euler_lh", "euler_rh",
        "euler_mean", "euler_z_protocol", "mind_min_vertices"]


def to_bool(s):
    """'True'/'False'/1.0/0.0/NaN (pending) → bool, pending = False."""
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--query", default="pass_all")
    ap.add_argument("--groups", default="cn,mci,ad")
    a = ap.parse_args()

    q = pd.read_csv(QC, sep="\t", na_values=["n/a"], keep_default_na=False, dtype={"missing_parcels": str})
    for c in FLAGS:
        q[c] = to_bool(q[c])
    groups = [g.strip() for g in a.groups.split(",")]
    sel = q[q.group.isin(groups)].query(a.query).copy()
    sel["group"] = pd.Categorical(sel.group, categories=["cn", "mci", "ad"])
    sel = sel.sort_values(["group", "participant_id"]).reset_index(drop=True)
    if sel.empty:
        raise SystemExit("Không có subject nào qua bộ lọc.")

    parcels = pd.read_csv(FEAT / "parcels.tsv", sep="\t")["name"].tolist()
    alff = pd.read_csv(FEAT / "alff.tsv", sep="\t", index_col=0)[parcels]
    reho = pd.read_csv(FEAT / "reho.tsv", sep="\t", index_col=0)[parcels]

    n = len(sel)
    fc = np.empty((n, 200, 200), np.float32)
    mind = np.empty((n, 200, 200), np.float32)
    problems = []
    for i, s in enumerate(sel.participant_id):
        for arr, f in ((fc, FEAT / f"fc/{s}.npy"), (mind, FEAT / f"mind/{s}.npy")):
            if not f.is_file():
                problems.append(f"{s}: thiếu {f.name} ({f.parent.name})")
                arr[i] = np.nan
                continue
            arr[i] = np.load(f)
        if s not in alff.index or s not in reho.index:
            problems.append(f"{s}: thiếu ALFF/ReHo")
    if problems:
        raise SystemExit("Thiếu features (bảng QC cũ hơn features? chạy lại 03_qc_final.py):\n  " + "\n  ".join(problems))
    alff_a = alff.loc[sel.participant_id].to_numpy(np.float32)
    reho_a = reho.loc[sel.participant_id].to_numpy(np.float32)

    # Kiểm tra nhất quán: NaN của FC (ngoài đường chéo) đúng bằng số parcel thiếu trong bảng QC
    off = ~np.eye(200, dtype=bool)
    nan_parcels = np.isnan(fc).all(axis=2).sum(1)
    bad = sel.participant_id[nan_parcels != sel.n_missing_parcels.fillna(-1).to_numpy()].tolist()
    if bad:
        raise SystemExit(f"Số parcel NaN trong FC khác n_missing_parcels: {bad[:10]}")
    if np.isnan(mind[:, off]).any():
        raise SystemExit("MIND có NaN ngoài đường chéo")

    out = WORK / "datasets" / a.name
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in KEEP if c in sel.columns]
    sel[cols].to_csv(out / "subjects.tsv", sep="\t", index=False, na_rep="n/a")
    np.save(out / "fc.npy", fc)
    np.save(out / "mind.npy", mind)
    np.save(out / "alff.npy", alff_a)
    np.save(out / "reho.npy", reho_a)
    counts = sel.group.value_counts().reindex(["cn", "mci", "ad"]).fillna(0).astype(int).to_dict()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "query": a.query, "groups": groups,
            "n": n, "counts": counts, "n_with_missing_parcels": int((nan_parcels > 0).sum()),
            "qc_final_mtime": dt.datetime.fromtimestamp(QC.stat().st_mtime).isoformat(timespec="seconds"),
            "git_commit": commit, "atlas_dir": str(FEAT / "atlas"), "fc": "Pearson r, chưa Fisher z",
            "parcels": str(FEAT / "parcels.tsv")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"{a.name}: {n} subject {counts}, query '{a.query}' → {out}")


if __name__ == "__main__":
    main()
