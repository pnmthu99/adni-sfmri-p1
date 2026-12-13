#!/usr/bin/env python3
"""Aim 2 – baseline cổ điển (LR, SVM tuyến tính, XGBoost) trên cạnh FC / MIND / residual normative, nested CV.

Cách dùng:
  source config/model_env.sh && $MODEL_PY 03_models/02_baselines.py --dataset main --out debug \\
      [--tasks cn_mci,mci_ad,cn_ad,cn_mci_ad] [--sets fc,fc_mind,fc_mind_z] [--models lr,svm,xgb] \\
      [--outer 5 --repeats 1 --seed 0]

Mỗi outer fold (bộ chia dùng chung, cvlib.make_splits, lưu splits.tsv):
  1. normative (normlib.fold_features) học trên CN của outer train → FC/MIND sau ComBat + z cho mọi subject
     (CN train nhận z out-of-fold trong train) — không đụng dữ liệu test.
  2. với mỗi task (tập con nhóm), bộ đặc trưng, model: GridSearchCV (StratifiedKFold 3, balanced accuracy)
     trên outer train, trọng số lớp nghịch tần suất, dự đoán outer test.
Bộ đặc trưng (vector tam giác trên, 19 900 cạnh mỗi loại): fc | fc_mind | fc_mind_z  (ablation Aim 2).
LR/SVM: chuẩn hóa → PCA giữ đủ thành phần (n_train) → model L2. Với phạt L2, nghiệm nằm trong không gian các
mẫu train nên PCA đầy đủ cho cùng kết quả, chỉ nhanh hơn nhiều (p ≈ 60 000 ≫ n).
Đầu ra $WORK/results/aim2/<out>/: predictions.tsv, metrics_fold.tsv, metrics_summary.tsv, splits.tsv, config.json
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
import cvlib as cv  # noqa: E402
import normlib as nl  # noqa: E402

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
SETS = {"fc": ["Y"], "fc_mind": ["Y", "M"], "fc_mind_z": ["Y", "M", "Z"]}
warnings.filterwarnings("ignore", category=UserWarning)


def xgb_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build(model, n_classes):
    if model == "lr":
        clf = LogisticRegression(class_weight="balanced", max_iter=5000)
        grid = {"clf__C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]}
    elif model == "svm":
        clf = LinearSVC(class_weight="balanced", max_iter=20000)
        grid = {"clf__C": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}
    elif model == "xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
                            tree_method="hist", device=xgb_device(), n_jobs=4, verbosity=0,
                            objective="binary:logistic" if n_classes == 2 else "multi:softprob")
        return Pipeline([("clf", clf)]), {"clf__max_depth": [2, 3]}
    else:
        raise ValueError(model)
    return Pipeline([("sc", StandardScaler()), ("pca", PCA(svd_solver="full")), ("clf", clf)]), grid


def scores(est, X, n_classes):
    """Xác suất (LR, XGB) hoặc điểm quyết định (SVM) dạng n × C; argmax = lớp dự đoán, AUC dùng được."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)
    d = est.decision_function(X)
    return np.column_stack([-d, d]) if d.ndim == 1 else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--out", default="debug")
    ap.add_argument("--tasks", default=",".join(cv.TASKS))
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--models", default="lr,svm,xgb")
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-batch", type=int, default=20)
    a = ap.parse_args()
    tasks, sets, models = a.tasks.split(","), a.sets.split(","), a.models.split(",")
    out = WORK / "results/aim2" / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    s, fc, mind, atlas, meta = nl.load_dataset(WORK / "datasets" / a.dataset)
    ref = (s.group == "cn").to_numpy()
    batch, bmap = nl.merge_batches(s.protocol, s.manufacturer, ref, a.min_batch, phase=s.phase)
    age, fd, sex = s.age.to_numpy(float), s.mean_fd.to_numpy(float), (s.sex == "F").to_numpy(float)
    fc_e, mind_e = nl.edges(fc), nl.edges(mind)
    splits = cv.make_splits(s.group, batch, a.outer, a.repeats, a.seed)
    cv.save_splits(out / "splits.tsv", s.participant_id.to_numpy(), splits)
    (out / "config.json").write_text(json.dumps({**vars(a), "dataset_meta": meta, "batch_map": bmap,
                                                 "xgb_device": xgb_device()}, indent=2, default=str))
    print(f"{len(s)} subject {s.group.value_counts().to_dict()}; {len(splits)} outer fold; "
          f"tasks {tasks}; sets {sets}; models {models}", flush=True)

    preds, rows = [], []
    for r, k, tr, te in splits:
        train_cn = tr[ref[tr]]
        feats = dict(zip("YMZ", nl.fold_features(fc_e, mind_e, age, sex, fd, batch, train_cn,
                                                 seed=a.seed + r, atlas=atlas)))
        print(f"[r{r} f{k}] normative xong (CN train {len(train_cn)}), {time.time() - t0:.0f} s", flush=True)
        for task in tasks:
            classes = cv.TASKS[task]
            g = s.group.to_numpy()
            tr_t, te_t = tr[np.isin(g[tr], classes)], te[np.isin(g[te], classes)]
            ytr = np.array([classes.index(v) for v in g[tr_t]])
            yte = np.array([classes.index(v) for v in g[te_t]])
            for fs in sets:
                Xtr = np.hstack([feats[c][tr_t] for c in SETS[fs]])
                Xte = np.hstack([feats[c][te_t] for c in SETS[fs]])
                for model in models:
                    est, grid = build(model, len(classes))
                    gs = GridSearchCV(est, grid, cv=StratifiedKFold(3, shuffle=True, random_state=a.seed + r),
                                      scoring="balanced_accuracy", n_jobs=1, refit=True)
                    fit_kw = {"clf__sample_weight": cv.class_weights(ytr)} if model == "xgb" else {}
                    t1 = time.time()
                    gs.fit(Xtr, ytr, **fit_kw)
                    sc = scores(gs.best_estimator_, Xte, len(classes))
                    m = cv.metrics(yte, sc, classes)
                    rows.append({"repeat": r, "fold": k, "task": task, "set": fs, "model": model,
                                 "best": json.dumps(gs.best_params_), "seconds": round(time.time() - t1, 1), **m})
                    for i, idx in enumerate(te_t):
                        preds.append({"participant_id": s.participant_id[idx], "repeat": r, "fold": k,
                                      "task": task, "set": fs, "model": model, "y": int(yte[i]),
                                      **{f"score_{c}": float(sc[i, j]) for j, c in enumerate(classes)}})
                    print(f"  {task:9s} {fs:10s} {model:4s} bacc {m['balanced_accuracy']:.3f} "
                          f"auc {m['auc']:.3f} ({time.time() - t1:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(out / "metrics_fold.tsv", sep="\t", index=False, float_format="%.4f")
        pd.DataFrame(preds).to_csv(out / "predictions.tsv", sep="\t", index=False, float_format="%.5g")

    # tổng hợp: trung bình ± SD qua fold, và metric trên dự đoán gộp mọi fold (mỗi repeat)
    df = pd.DataFrame(rows)
    pr = pd.DataFrame(preds)
    summ = []
    for (task, fs, model), d in df.groupby(["task", "set", "model"]):
        classes = cv.TASKS[task]
        pooled = []
        for r, p in pr[(pr.task == task) & (pr.set == fs) & (pr.model == model)].groupby("repeat"):
            pooled.append(cv.metrics(p.y.to_numpy(), p[[f"score_{c}" for c in classes]].to_numpy(), classes))
        row = {"task": task, "set": fs, "model": model, "n_folds": len(d)}
        for mname in ["balanced_accuracy", "auc", "macro_f1", "sensitivity", "specificity"]:
            if mname in d:
                row[f"{mname}_mean"] = d[mname].mean()
                row[f"{mname}_sd"] = d[mname].std()
                v = [p[mname] for p in pooled if mname in p]
                row[f"{mname}_pooled"] = np.mean(v) if v else np.nan
        summ.append(row)
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "metrics_summary.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sm[["task", "set", "model", "balanced_accuracy_mean", "balanced_accuracy_sd", "auc_mean"]]
              .round(3).to_string(index=False))
    print(f"→ {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
