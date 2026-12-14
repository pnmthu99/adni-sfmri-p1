#!/usr/bin/env python3
"""Aim 2/3 – đánh giá bản đồ gate/attention của Graph Transformer (đầu ra 03_graph_transformer.py).

Cách dùng:
  source config/model_env.sh && $MODEL_PY 03_models/04_gate_eval.py --run gt_debug [--top 0.01]

Ba câu hỏi (luận điểm "gate diễn giải tốt hơn attention", PROJECT_SUMMARY mục Aim 2/3):
  1. Ổn định: top cạnh (theo bản đồ trung bình mỗi fold) có lặp lại giữa các fold không?
     → Jaccard top-k từng cặp fold + tương quan Spearman toàn bản đồ, trung bình các cặp.
  2. Khớp độ lệch: cạnh có gate/attention cao có phải cạnh lệch chuẩn nhiều (|z|) không?
     → Spearman(bản đồ, |z| cùng lớp) mỗi fold; và bản đồ phân biệt (lớp bệnh nặng nhất − lớp nhẹ nhất)
       so với hiệu |z| tương ứng.
  3. Faithfulness: xóa top-k% cặp node theo gate / attention / |z| / ngẫu nhiên (faithfulness.tsv, cần chạy với
     --faithfulness; mode full = xóa cả ở đầu vào, attn = chỉ chặn attention) → trung bình qua fold; AOPC =
     trung bình độ tụt xác suất lớp thật qua các k.
Bản đồ xét: gate_<lớp>, attn_<lớp>, và bản đồ phân biệt diff = <lớp cuối> − <lớp đầu> (ví dụ AD − CN).
Đầu ra $WORK/results/aim2/<run>/eval/: stability.tsv, alignment.tsv, faithfulness_summary.tsv
"""
import argparse
import itertools
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
TASKS = {"cn_mci": ["cn", "mci"], "mci_ad": ["mci", "ad"], "cn_ad": ["cn", "ad"], "cn_mci_ad": ["cn", "mci", "ad"]}


def load_maps(run):
    """{(task, variant): [(repeat, fold, {tên: vector})]}"""
    out = {}
    for f in sorted((run / "maps").glob("*.npz")):
        m = re.match(r"r(\d+)_f(\d+)_(cn_mci_ad|cn_mci|mci_ad|cn_ad)_(.+)\.npz", f.name)
        if not m:
            continue
        r, k, task, var = int(m[1]), int(m[2]), m[3], m[4]
        d = dict(np.load(f))
        cls = TASKS[task]
        for kind in ("gate", "attn", "zabs"):
            if f"{kind}_{cls[0]}" in d and f"{kind}_{cls[-1]}" in d:
                d[f"{kind}_diff"] = d[f"{kind}_{cls[-1]}"] - d[f"{kind}_{cls[0]}"]
        out.setdefault((task, var), []).append((r, k, d))
    return out


def topk(v, frac):
    k = max(1, int(round(frac * len(v))))
    return set(np.argsort(-v)[:k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="thư mục trong $WORK/results/aim2")
    ap.add_argument("--top", type=float, default=0.01, help="tỉ lệ cạnh top cho Jaccard (mặc định 1% ≈ 199)")
    a = ap.parse_args()
    run = WORK / "results/aim2" / a.run
    ev = run / "eval"
    ev.mkdir(exist_ok=True)
    maps = load_maps(run)

    stab, align = [], []
    for (task, var), folds in sorted(maps.items()):
        names = sorted(set.intersection(*[set(d) for _, _, d in folds]))
        for name in [n for n in names if not n.startswith("zabs")]:
            vecs = [d[name] for _, _, d in folds]
            if len(vecs) >= 2:
                jac = [len(topk(x, a.top) & topk(y, a.top)) / len(topk(x, a.top) | topk(y, a.top))
                       for x, y in itertools.combinations(vecs, 2)]
                rho = [spearmanr(x, y)[0] for x, y in itertools.combinations(vecs, 2)]
                stab.append({"task": task, "set": var, "map": name, "n_folds": len(vecs),
                             "jaccard_top": np.mean(jac), "spearman": np.mean(rho)})
            zname = "zabs_" + name.split("_", 1)[1]
            if zname in names:
                rz = [spearmanr(d[name], d[zname])[0] for _, _, d in folds]
                ov = [len(topk(d[name], a.top) & topk(d[zname], a.top)) / max(1, len(topk(d[name], a.top)))
                      for _, _, d in folds]
                align.append({"task": task, "set": var, "map": name, "vs": zname,
                              "spearman_mean": np.mean(rz), "spearman_sd": np.std(rz),
                              "top_overlap": np.mean(ov)})
    st, al = pd.DataFrame(stab), pd.DataFrame(align)
    st.to_csv(ev / "stability.tsv", sep="\t", index=False, float_format="%.4f")
    al.to_csv(ev / "alignment.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        if len(st):
            print(f"== Ổn định giữa fold (Jaccard top {a.top:.0%}, Spearman) ==")
            print(st[st["map"].str.endswith("diff")].round(3).to_string(index=False))
        if len(al):
            print("\n== Khớp với |z| (Spearman, tỉ lệ top trùng) ==")
            print(al[al["map"].str.endswith("diff")].round(3).to_string(index=False))

    ff = run / "faithfulness.tsv"
    if ff.exists():
        f = pd.read_csv(ff, sep="\t")
        if "mode" not in f:
            f["mode"] = "attn"
        fs = (f[f.source != "none"].groupby(["mode", "task", "set", "source", "frac"])
              [["balanced_accuracy", "auc", "p_true_drop"]].mean().reset_index())
        base = f[(f.source == "none") & (f["mode"] == f["mode"].iloc[0])].groupby(["task", "set"])[
            ["balanced_accuracy", "auc"]].mean()
        aopc = fs.groupby(["mode", "task", "set", "source"]).p_true_drop.mean().rename("aopc").reset_index()
        fs = fs.merge(aopc, on=["mode", "task", "set", "source"])
        fs.to_csv(ev / "faithfulness_summary.tsv", sep="\t", index=False, float_format="%.4f")
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print("\n== Faithfulness: AOPC (độ tụt xác suất lớp thật, trung bình các k; lớn hơn = chỉ đúng hơn) ==")
            print(aopc.pivot_table(index=["mode", "task", "set"], columns="source", values="aopc").round(4)
                  .to_string())
            print("\nHiệu năng gốc (không xóa):")
            print(base.round(3).to_string())
    print(f"\n→ {ev}")


if __name__ == "__main__":
    main()
