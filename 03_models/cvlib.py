"""Aim 2: chia fold dùng chung, task, trọng số lớp, metric.

Quy ước (PROJECT_SUMMARY, chốt 2026-12-11/12):
- Một bộ chia outer DÙNG CHUNG cho mọi task (CN/MCI, MCI/AD, CN/AD, 3 lớp) và mọi model: chia trên toàn bộ subject
  của dataset, phân tầng theo nhóm × batch; task chỉ lấy tập con. Normative chỉ học trên CN của outer train.
- Lặp R lần (seed khác nhau); hyperparameter chọn bằng inner CV trong outer train (nested CV).
- Mất cân bằng lớp: loss/class_weight nghịch tần suất (chính); không SMOTE, không oversample trước khi chia,
  không chỉnh ngưỡng. Metric chính: balanced accuracy, AUC; thêm sensitivity/specificity (2 lớp),
  macro-F1 + ma trận nhầm lẫn (3 lớp).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

TASKS = {"cn_mci": ["cn", "mci"], "mci_ad": ["mci", "ad"], "cn_ad": ["cn", "ad"], "cn_mci_ad": ["cn", "mci", "ad"]}


def make_splits(groups, batch, n_outer=5, repeats=1, seed=0):
    """Trả list [(repeat, fold, train_idx, test_idx)]. Phân tầng nhóm × batch; tầng quá nhỏ (< n_outer) gộp
    về chỉ theo nhóm."""
    groups, batch = np.asarray(groups), np.asarray(batch)
    strata = pd.Series([f"{g}|{b}" for g, b in zip(groups, batch)])
    small = strata.map(strata.value_counts()) < n_outer
    strata[small] = groups[small.to_numpy()]
    out = []
    for r in range(repeats):
        skf = StratifiedKFold(n_outer, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(skf.split(np.zeros(len(groups)), strata)):
            out.append((r, k, tr, te))
    return out


def save_splits(path, subjects, splits):
    rows = [{"participant_id": subjects[i], "repeat": r, "fold": k}
            for r, k, _, te in splits for i in te]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def class_weights(y):
    """Trọng số mẫu nghịch tần suất, trung bình = 1 (giống class_weight='balanced')."""
    y = np.asarray(y)
    cls, cnt = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(cls) * n) for c, n in zip(cls, cnt)}
    return np.array([w[v] for v in y])


def metrics(y, prob, classes):
    """y: nhãn số 0..C−1; prob: n × C. Trả dict metric."""
    y = np.asarray(y)
    pred = prob.argmax(1)
    m = {"n": int(len(y)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
         "macro_f1": float(f1_score(y, pred, average="macro"))}
    if len(classes) == 2:
        m["auc"] = float(roc_auc_score(y, prob[:, 1])) if len(np.unique(y)) == 2 else np.nan
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m["sensitivity"] = float(tp / (tp + fn)) if tp + fn else np.nan   # lớp thứ 2 (bệnh nặng hơn) = dương
        m["specificity"] = float(tn / (tn + fp)) if tn + fp else np.nan
    else:
        # AUC một-với-phần-còn-lại, trung bình macro; tính tay để dùng được cả điểm quyết định (SVM) không
        # phải xác suất (sklearn đòi tổng hàng = 1). Với xác suất, kết quả bằng roc_auc_score(multi_class="ovr").
        aucs = [roc_auc_score(y == c, prob[:, c]) for c in range(len(classes)) if 0 < (y == c).sum() < len(y)]
        m["auc"] = float(np.mean(aucs)) if len(aucs) == len(classes) else np.nan
        m["confusion"] = json.dumps(confusion_matrix(y, pred, labels=list(range(len(classes)))).tolist())
    return m


def summarize(rows, preds):
    """Tổng hợp theo (task, set, model): trung bình ± SD qua fold và metric trên dự đoán gộp mọi fold (mỗi
    repeat, rồi trung bình các repeat)."""
    df, pr = pd.DataFrame(rows), pd.DataFrame(preds)
    out = []
    for (task, fs, model), d in df.groupby(["task", "set", "model"]):
        classes = TASKS[task]
        pooled = [metrics(p.y.to_numpy(), p[[f"score_{c}" for c in classes]].to_numpy(), classes)
                  for _, p in pr[(pr.task == task) & (pr.set == fs) & (pr.model == model)].groupby("repeat")]
        row = {"task": task, "set": fs, "model": model, "n_folds": len(d)}
        for m in ["balanced_accuracy", "auc", "macro_f1", "sensitivity", "specificity"]:
            if m in d:
                row[f"{m}_mean"], row[f"{m}_sd"] = d[m].mean(), d[m].std()
                v = [p[m] for p in pooled if m in p]
                row[f"{m}_pooled"] = np.mean(v) if v else np.nan
        out.append(row)
    return pd.DataFrame(out)
