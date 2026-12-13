#!/usr/bin/env python3
"""Aim 1: normative model FC (chỉ học trên CN), cross-fitting K fold → residual chuẩn hóa (z) cho mọi subject.

Cách dùng (môi trường conda adni-model, xem config/model_env.sh):
  source config/model_env.sh && $MODEL_PY 03_models/01_normative.py --dataset main --out main
  Tùy chọn: --folds 5 --seed 0 --min-batch 20 --batch-by protocol|protocol_phase --no-combat --kappa cv|<số>

  CN : chia K fold phân tầng theo batch; mỗi CN nhận dự đoán out-of-fold (model không thấy người đó).
  MCI/AD: dự đoán = trung bình K model (mỗi model học trên (K−1)/K CN).
Mô hình: xem 03_models/normlib.py. So sánh trên CN out-of-fold (R² theo cạnh, giữa các subject):
  cov        tuổi, tuổi², giới, mean FD, batch (không MIND)
  mind_edge  + MIND, độ dốc riêng từng cạnh (κ = 0)
  mind_pool  + MIND, độ dốc chung theo khoảng cách + cặp mạng (κ = ∞)
  main       + MIND, κ chọn bằng CV trong train (dùng cho residual)
R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ_train)², tức phần phương sai GIỮA CÁC SUBJECT của từng cạnh được giải thích.

Đầu ra $WORK/normative/<out>/:
  subjects.tsv   subject, nhóm, batch, fold (CN), mean_abs_z, frac_abs_z_gt2 (main và cov)
  z_main.npy, z_cov.npy, yhat_main.npy   n × 19 900 float32, thứ tự cạnh = tam giác trên (np.triu_indices(200, 1))
  edges.tsv      i, j, distance, network_pair, r2_<biến thể>, b_mind (trung bình fold), sd
  summary.json   cấu hình, batch gộp, κ từng fold, R² tổng, so sánh độ lệch giữa nhóm
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
import normlib as nl  # noqa: E402

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
VARIANTS = ["cov", "mind_edge", "mind_pool", "main"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-batch", type=int, default=20)
    ap.add_argument("--batch-by", choices=["protocol", "protocol_phase"], default="protocol_phase",
                    help="protocol_phase (chốt 2026-12-13: độ dài bản chụp khác theo phase) hoặc chỉ protocol")
    ap.add_argument("--kappa", default="cv")
    ap.add_argument("--no-combat", action="store_true")
    a = ap.parse_args()
    out = WORK / "normative" / (a.out or a.dataset)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    s, fc, mind, atlas, meta = nl.load_dataset(WORK / "datasets" / a.dataset)
    n, E = len(s), len(nl.IU[0])
    ref = (s.group == "cn").to_numpy()
    batch, bmap = nl.merge_batches(s.protocol, s.manufacturer, ref, a.min_batch,
                                   phase=s.phase if a.batch_by == "protocol_phase" else None)
    s["batch"] = batch
    age, fd = s.age.to_numpy(float), s.mean_fd.to_numpy(float)
    sex = (s.sex == "F").to_numpy(float)
    if np.isnan(age).any() or np.isnan(fd).any():
        raise SystemExit("Thiếu tuổi hoặc mean FD")
    fc_e, mind_e = nl.edges(fc), nl.edges(mind)
    print(f"{n} subject (CN {ref.sum()}), {E} cạnh. Batch: {dict(pd.Series(batch[ref]).value_counts())}; "
          f"gộp: { {k: v for k, v in bmap.items() if k != v} }", flush=True)

    cn = np.where(ref)[0]
    pt = np.where(~ref)[0]
    try:
        folds = list(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(cn, batch[cn]))
    except ValueError:
        folds = list(KFold(a.folds, shuffle=True, random_state=a.seed).split(cn))

    Y = np.full((n, E), np.nan)           # FC quan sát sau ComBat (CN: theo fold của nó; bệnh: trung bình)
    Y0 = np.full((n, E), np.nan)          # ȳ train (dự đoán "chỉ hệ số chặn")
    yh = {v: np.zeros((n, E)) for v in VARIANTS}
    z = {v: np.zeros((n, E)) for v in ("main", "cov")}
    fold_of = np.full(n, -1)
    kappas, b_sum, sd_sum, inner = [], np.zeros(E), np.zeros(E), []
    w_pt = 1.0 / len(folds)
    for k, (tr, te) in enumerate(folds):
        tr, te = cn[tr], cn[te]
        fold_of[te] = k
        args = lambda idx: (fc_e[idx], mind_e[idx], age[idx], sex[idx], fd[idx], batch[idx])  # noqa: E731
        m = nl.FCNormative(atlas, kappa=a.kappa if a.kappa == "cv" else float(a.kappa),
                           combat=not a.no_combat, seed=a.seed).fit(*args(tr))
        c = nl.FCNormative(atlas, use_mind=False, combat=not a.no_combat).fit(*args(tr))
        kappas.append(m.kappa_)
        inner.append(getattr(m, "inner_sse", None))
        b_sum += m.b / len(folds)
        sd_sum += m.sd / len(folds)
        for idx, w in ((te, 1.0), (pt, w_pt)):
            if len(idx) == 0:
                continue
            yo, yhm, zm = m.predict(*args(idx))
            _, yhc, zc = c.predict(*args(idx))
            Y[idx] = (np.nan_to_num(Y[idx]) * (w != 1.0)) + w * yo
            Y0[idx] = (np.nan_to_num(Y0[idx]) * (w != 1.0)) + w * m.y_mean_train
            yh["main"][idx] += w * yhm
            yh["cov"][idx] += w * yhc
            yh["mind_edge"][idx] += w * m.predict(*args(idx), slope=m.b_edge)[1]
            yh["mind_pool"][idx] += w * m.predict(*args(idx), slope=m.b_pooled)[1]
            z["main"][idx] += w * zm
            z["cov"][idx] += w * zc
        print(f"  fold {k + 1}/{len(folds)}: train {len(tr)}, test CN {len(te)}, κ = {m.kappa_}, "
              f"{time.time() - t0:.0f} s", flush=True)

    # R² out-of-fold trên CN, theo cạnh và tổng
    yc, y0c = Y[cn], Y0[cn]
    sst = ((yc - y0c) ** 2).sum(0)
    r2 = {v: 1 - ((yc - yh[v][cn]) ** 2).sum(0) / sst for v in VARIANTS}
    r2_tot = {v: float(1 - ((yc - yh[v][cn]) ** 2).sum() / sst.sum()) for v in VARIANTS}

    # độ lệch theo subject
    for v in ("main", "cov"):
        s[f"mean_abs_z_{v}"] = np.abs(z[v]).mean(1)
        s[f"frac_abs_z_gt2_{v}"] = (np.abs(z[v]) > 2).mean(1)
    s["fold"] = fold_of
    groups = {g: s.loc[s.group == g, "mean_abs_z_main"].to_numpy() for g in ("cn", "mci", "ad")}
    comp = {}
    for g1, g2 in (("cn", "mci"), ("cn", "ad"), ("mci", "ad")):
        if len(groups[g1]) and len(groups[g2]):
            u = stats.mannwhitneyu(groups[g2], groups[g1], alternative="greater")
            comp[f"{g2}>{g1}"] = {"median": [float(np.median(groups[g1])), float(np.median(groups[g2]))],
                                  "p_one_sided": float(u.pvalue)}
    order = s.group.map({"cn": 0, "mci": 1, "ad": 2})
    rho = stats.spearmanr(order, s.mean_abs_z_main)
    comp["trend_cn<mci<ad"] = {"spearman_rho": float(rho.statistic), "p": float(rho.pvalue)}

    # lưu
    cols = ["participant_id", "group", "protocol", "batch", "fold", "age", "sex", "mean_fd",
            "mean_abs_z_main", "frac_abs_z_gt2_main", "mean_abs_z_cov", "frac_abs_z_gt2_cov"]
    s[cols].to_csv(out / "subjects.tsv", sep="\t", index=False, float_format="%.5g")
    np.save(out / "z_main.npy", z["main"].astype(np.float32))
    np.save(out / "z_cov.npy", z["cov"].astype(np.float32))
    np.save(out / "yhat_main.npy", yh["main"].astype(np.float32))
    ed = pd.DataFrame({"i": nl.IU[0], "j": nl.IU[1], "distance": atlas["distance"],
                       "network_pair": atlas["network_pair"], "b_mind": b_sum, "sd": sd_sum,
                       **{f"r2_{v}": r2[v] for v in VARIANTS}})
    ed.to_csv(out / "edges.tsv", sep="\t", index=False, float_format="%.5g")
    summ = {"dataset": a.dataset, "dataset_meta": meta, "n": int(n), "n_cn": int(ref.sum()),
            "folds": a.folds, "seed": a.seed, "combat": not a.no_combat, "min_batch": a.min_batch, "batch_by": a.batch_by,
            "batch_map": bmap, "batch_counts_cn": {k: int(v) for k, v in pd.Series(batch[ref]).value_counts().items()},
            "kappa_per_fold": kappas, "inner_sse": inner, "r2_total": r2_tot,
            "r2_edge_median": {v: float(np.median(r2[v])) for v in VARIANTS},
            "frac_edges_mind_gain_gt0": float(np.mean(r2["main"] > r2["cov"])),
            "group_deviation": comp, "seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=str))

    print("R² tổng (CN out-of-fold): " + ", ".join(f"{v} {r2_tot[v]:.4f}" for v in VARIANTS))
    print("R² trung vị theo cạnh:   " + ", ".join(f"{v} {np.median(r2[v]):.4f}" for v in VARIANTS))
    print(f"Cạnh có R² main > cov: {np.mean(r2['main'] > r2['cov']):.1%}")
    for g, x in groups.items():
        if len(x):
            print(f"  {g}: n {len(x)}, mean|z| trung vị {np.median(x):.3f}")
    for k, v in comp.items():
        print(f"  {k}: {v}")
    print(f"→ {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
