#!/usr/bin/env python3
"""Aim 2 – Graph Transformer (edge-biased / deviation-gated) và baseline graph (GCN, GAT, BrainNetCNN, BNT), gtlib.py;
nested CV dùng chung bộ chia với baseline cổ điển.

Cách dùng:
  source config/model_env.sh && $MODEL_PY 03_models/03_graph_transformer.py --dataset main --out gt_debug \\
      [--tasks cn_mci,mci_ad,cn_ad,cn_mci_ad] [--archs gt,gcn,gat,bnc,bnt] [--variants ...] [--faithfulness] \\
      [--outer 5 --repeats 1 --seed 0] [--d 64 --layers 3 --heads 4 --dropout 0.2 --lr 1e-3 --epochs 300]

Mỗi outer fold (cvlib.make_splits, cùng seed/outer/min-batch → cùng bộ chia với 02_baselines.py):
  1. normlib.fold_features trên CN của outer train → FC/MIND sau ComBat + z Aim 1 (CN train: z out-of-fold).
     Lưu cache $WORK/cache/aim2/<khóa>/r<r>_f<k>.npz (khóa = dataset + meta + tham số chia), chạy lại dùng lại.
  2. ALFF: log, trừ trung bình log trong subject (≈ mALFF; ALFF thô lệch tới 10⁴ lần giữa protocol), ReHo:
     ComBat học trên CN outer train rồi chuẩn hóa theo outer train.
  3. Mỗi task × biến thể: tách 15% outer train (phân tầng theo lớp) làm validation để dừng sớm theo loss CE có
     trọng số lớp; train AdamW, CE trọng số nghịch tần suất; dự đoán outer test bằng model tốt nhất trên val.
     z_gate_net: NormNet khởi động trước trên CN outer train (NLL), rồi học tiếp cùng lúc (λ·NLL trên CN),
     z vào gate qua detach.
Đầu ra $WORK/results/aim2/<out>/: predictions.tsv, metrics_fold.tsv, metrics_summary.tsv, splits.tsv,
config.json, train_log.tsv, tuning.tsv (--tune: điểm inner CV mỗi cấu hình), faithfulness.tsv (--faithfulness), maps/r<r>_f<k>_<task>_<biến thể>.npz (gate và attention lớp cuối, trung bình theo
lớp thật trên subject test, kèm |z| trung bình, vector cạnh tam giác trên — dùng cho Aim 3 / 04_gate_eval.py).
Biến thể: gt → gl.VARIANTS (fc, fc_mind, z_bias, z_gate, z_gate_net); gcn/gat/bnc/bnt → gl.BASE_SETS (fc, fc_mind,
fc_mind_z). Cột `model` trong kết quả = kiến trúc, `set` = biến thể.
"""
import argparse
import copy
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
import cvlib as cv  # noqa: E402
import gtlib as gl  # noqa: E402
import normlib as nl  # noqa: E402

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))


# ---------------------------------------------------------------- chuẩn bị dữ liệu mỗi fold
def cached_fold_features(cache_dir, r, k, *args, **kw):
    f = cache_dir / f"r{r}_f{k}.npz" if cache_dir else None
    if f is not None and f.exists():
        d = np.load(f)
        return d["Y"], d["M"], d["Z"]
    Y, M, Z = nl.fold_features(*args, **kw)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, Y=Y, M=M, Z=Z)
        tmp.rename(f)
    return Y, M, Z


def node_features(alff, reho, train_cn, train, batch, age, sex):
    la = np.log(np.clip(alff, 1e-12, None))
    la = la - np.nanmean(la, 1, keepdims=True)
    out = []
    for x in (la, reho):
        cb = nl.Combat().fit(x[train_cn], batch[train_cn], age[train_cn], sex[train_cn])
        h = cb.transform(x, batch, age, sex)
        mu, sd = np.nanmean(h[train], 0), np.nanstd(h[train], 0) + 1e-6
        out.append(np.nan_to_num((h - mu) / sd))
    return np.stack(out, -1).astype(np.float32)                   # n × N × 2


class FoldData:
    """Mọi tensor của một outer fold trên GPU. Kênh cạnh cho bias/node: chuẩn hóa vô hướng theo outer train."""

    def __init__(self, Y, M, Z, node, cov, train, dev):
        def fill(V):
            mu = np.nanmean(V[train], 0)
            return np.where(np.isnan(V), mu, V), mu
        Yf, self.y_mean = fill(Y)
        Mf, self.m_mean = fill(M)
        self.y_sd = np.nanstd(Y[train], 0) + 1e-3
        sc = lambda V: (V - V[train].mean()) / (V[train].std() + 1e-6)  # noqa: E731
        self.D = {"Y": gl.dense(sc(Yf), dev), "M": gl.dense(sc(Mf), dev),
                  "Z": gl.dense(np.nan_to_num(Z), dev)}
        self.node = torch.as_tensor(node, device=dev)
        # cho NormNet: vector cạnh chưa chuẩn hóa + mặt nạ cạnh có dữ liệu
        self.Ye = torch.as_tensor(Yf.astype(np.float32), device=dev)
        self.Ymask = torch.as_tensor(~np.isnan(Y), device=dev)
        self.Me = torch.as_tensor(Mf.astype(np.float32), device=dev)
        self.cov = torch.as_tensor(cov.astype(np.float32), device=dev)
        self.iu = torch.as_tensor(np.stack(gl.IU), device=dev)

    def dense_t(self, v):
        out = torch.zeros(v.shape[0], gl.N, gl.N, device=v.device)
        out[:, self.iu[0], self.iu[1]] = v
        out[:, self.iu[1], self.iu[0]] = v
        return out


def forward(arch, model, norm, data, idx, variant, k_nn=20, record=False, drop=None, drop_inputs=False):
    """Trả (logits, gate B×N×N hoặc None). drop (B×N×N bool): cặp node bị xóa khỏi attention; drop_inputs=True
    xóa luôn cạnh đó ở mọi đầu vào (kênh bias, z của gate, giá trị trong hàng FC/MIND của node) — thay bằng 0 =
    trung bình train của kênh đã chuẩn hóa (z = 0: đúng kỳ vọng normative)."""
    if arch != "gt":
        chans = gl.BASE_SETS[variant]
        if arch == "bnc":
            return model(torch.stack([data.D[c][idx] for c in chans], 1)), None
        node = torch.cat([data.node[idx]] + [data.D[c][idx] for c in chans], -1)
        if arch == "bnt":
            return model(node), None
        return model(node, gl.knn_adj(data.D["Y"][idx], k_nn)), None
    use_mind, bias_ch, gsrc = gl.VARIANTS[variant]
    D = {c: data.D[c][idx] for c in set(bias_ch) | {"Y"} | ({"M"} if use_mind else set())}
    z = zmap(norm, data, idx, gsrc)
    if drop is not None and drop_inputs:
        D = {c: v.masked_fill(drop, 0.0) for c, v in D.items()}
        z = None if z is None else z.masked_fill(drop, 0.0)
    parts = [data.node[idx]]
    if getattr(model, "node_rows", True):
        parts += [D["Y"]] + ([D["M"]] if use_mind else [])
    ebias = torch.stack([D[c] for c in bias_ch], -1)
    return model(torch.cat(parts, -1), ebias, z, record, drop)


def zmap(norm, data, idx, gsrc):
    """z dạng ma trận cho gate: Aim 1 cố định ('aim1') hoặc NormNet ('net', đã detach)."""
    if gsrc == "aim1":
        return data.D["Z"][idx]
    if gsrc == "net":
        return data.dense_t(norm.z(data.Ye[idx], data.cov[idx], data.Me[idx]) * data.Ymask[idx])
    return None


def build_model(arch, variant, ncls, a):
    if arch == "gt":
        use_mind, bias_ch, gsrc = gl.VARIANTS[variant]
        rows = a.gt_node == "rows"
        m = gl.GraphTransformer(2 + (gl.N * (2 if use_mind else 1) if rows else 0), len(bias_ch), gsrc is not None,
                                ncls, a.d, a.heads, a.layers, a.dropout)
        m.node_rows = rows       # "local": node chỉ có mALFF/ReHo, thông tin cạnh buộc đi qua bias/gate/attention
        return m
    chans = gl.BASE_SETS[variant]
    if arch == "gcn":
        return gl.DenseGCN(2 + gl.N * len(chans), ncls, a.d, 2, a.dropout)
    if arch == "gat":
        return gl.DenseGAT(2 + gl.N * len(chans), ncls, a.d, a.heads, 2, a.dropout)
    if arch == "bnc":
        return gl.BrainNetCNN(len(chans), ncls, dropout=a.dropout)
    if arch == "bnt":
        return gl.BNT(2 + gl.N * len(chans), ncls, dropout=a.dropout)
    raise ValueError(arch)


# ---------------------------------------------------------------- hyperparameter
# Mặc định riêng từng kiến trúc (ghi đè tham số dòng lệnh chung): BNT theo mã gốc (lr 1e-4, dropout 0.1),
# BrainNetCNN theo bài gốc (dropout 0.5).
ARCH_DEFAULTS = {"bnt": {"lr": 1e-4, "dropout": 0.1}, "bnc": {"dropout": 0.5}}
# Lưới chỉnh trong inner CV (--tune). Nhỏ có chủ ý: chi phí = số cấu hình × inner fold × mỗi model.
GRIDS = {
    "gt":  {"d": [32, 64], "dropout": [0.2, 0.4], "lr": [3e-4, 1e-3]},
    "gcn": {"d": [32, 64], "dropout": [0.3, 0.5], "lr": [3e-4, 1e-3]},
    "gat": {"d": [32, 64], "dropout": [0.3, 0.5], "lr": [3e-4, 1e-3]},
    "bnt": {"dropout": [0.1, 0.3], "lr": [1e-4, 3e-4]},
    "bnc": {"dropout": [0.3, 0.5], "lr": [1e-4, 1e-3]},
}


def arch_args(a, arch, cfg=None):
    return argparse.Namespace(**{**vars(a), **ARCH_DEFAULTS.get(arch, {}), **(cfg or {})})


def grid_configs(arch, override=None):
    g = override or GRIDS[arch]
    keys = sorted(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def tune(arch, variant, data, tr_t, ytr, ncls, train_cn, a, dev, seed, grid=None):
    """Chọn cấu hình bằng inner CV (StratifiedKFold a.inner) trong outer train của task: mỗi inner fold tách tiếp
    a.val_frac làm validation dừng sớm, chấm trên inner test; chọn balanced accuracy trung bình cao nhất (hòa →
    loss CE thấp hơn). Đặc trưng normative/ComBat là của outer fold (học trên CN outer train, CN nhận z
    out-of-fold) — chỉ ảnh hưởng việc chọn cấu hình, không chạm outer test."""
    inner = list(StratifiedKFold(a.inner, shuffle=True, random_state=seed).split(tr_t, ytr))
    res = []
    for cfg in grid_configs(arch, grid):
        ac = arch_args(a, arch, cfg)
        bacc, loss = [], []
        for ii, (itr, ite) in enumerate(inner):
            fit, va, yfit, yva = train_test_split(tr_t[itr], ytr[itr], test_size=a.val_frac, stratify=ytr[itr],
                                                  random_state=seed + ii)
            model, norm, _ = train_model(arch, variant, data, fit, yfit, va, yva, ncls, train_cn, ac, dev, seed + ii)
            lo = predict(arch, model, norm, data, torch.as_tensor(tr_t[ite], device=dev), variant, ac.knn)[0]
            loss.append(F.cross_entropy(lo, torch.as_tensor(ytr[ite], device=dev)).item())
            bacc.append(cv.metrics(ytr[ite], lo.softmax(-1).cpu().numpy(), list(range(ncls)))["balanced_accuracy"])
            del model, norm
        res.append({**cfg, "inner_bacc": float(np.mean(bacc)), "inner_bacc_sd": float(np.std(bacc)),
                    "inner_loss": float(np.mean(loss))})
    best = max(res, key=lambda d: (round(d["inner_bacc"], 4), -d["inner_loss"]))
    return {k: best[k] for k in grid_configs(arch, grid)[0]}, res


# ---------------------------------------------------------------- train một model
def train_model(arch, variant, data, fit, yfit, va, yva, ncls, cn_train, a, dev, seed):
    torch.manual_seed(seed)
    model = build_model(arch, variant, ncls, a).to(dev)
    gsrc = gl.VARIANTS[variant][2] if arch == "gt" else None
    norm = None
    params = list(model.parameters())
    cn_t = torch.as_tensor(cn_train, device=dev)
    if gsrc == "net":
        norm = gl.NormNet(data.phi, data.cov.shape[1], data.y_mean, data.y_sd, data.m_mean).to(dev)
        opt_n = torch.optim.Adam(norm.parameters(), lr=1e-2)
        for _ in range(a.norm_warmup):                    # khởi động: chỉ NLL trên CN outer train
            opt_n.zero_grad()
            loss = norm.nll(data.Ye[cn_t], data.cov[cn_t], data.Me[cn_t], data.Ymask[cn_t]) \
                + a.norm_l2 * norm.penalty()
            loss.backward()
            opt_n.step()
        params += list(norm.parameters())
    # gate: lr riêng (mặc định 10× lr) và không weight decay — với lr chung, gate hầu như đứng yên trong vài
    # chục epoch trước khi dừng sớm (gỡ lỗi 2026-12-14: g chỉ trong 0.52–0.54)
    gate_p = list(model.gate.parameters()) if getattr(model, "gate", None) is not None else []
    gid = {id(p) for p in gate_p}
    groups = [{"params": [p for p in params if id(p) not in gid]}]
    if gate_p:
        groups.append({"params": gate_p, "lr": a.lr * a.gate_lr_mult, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    cnt = np.bincount(yfit, minlength=ncls)
    cls_w = torch.as_tensor(len(yfit) / (ncls * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    fit_t, yfit_t = torch.as_tensor(fit, device=dev), torch.as_tensor(yfit, device=dev)
    va_t, yva_t = torch.as_tensor(va, device=dev), torch.as_tensor(yva, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_ep, ep = np.inf, None, 0, 0
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(fit), generator=g).to(dev)
        for i in range(0, len(fit), a.batch_size):
            b = perm[i:i + a.batch_size]
            if len(b) < 2:
                continue
            logits, _ = forward(arch, model, norm, data, fit_t[b], variant, a.knn)
            loss = F.cross_entropy(logits, yfit_t[b], weight=cls_w)
            if norm is not None:
                nb = cn_t[torch.randint(len(cn_t), (a.batch_size,), generator=g).to(dev)]
                loss = loss + a.norm_lambda * (norm.nll(data.Ye[nb], data.cov[nb], data.Me[nb], data.Ymask[nb])
                                               + a.norm_l2 * norm.penalty())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vl = F.cross_entropy(predict(arch, model, norm, data, va_t, variant, a.knn)[0], yva_t, weight=cls_w).item()
        if vl < best - 1e-4:
            best, best_ep = vl, ep
            best_state = (copy.deepcopy(model.state_dict()),
                          copy.deepcopy(norm.state_dict()) if norm is not None else None)
        elif ep - best_ep >= a.patience and ep >= a.min_epochs:
            break
    model.load_state_dict(best_state[0])
    if norm is not None:
        norm.load_state_dict(best_state[1])
    model.eval()
    return model, norm, {"best_epoch": best_ep, "epochs_run": ep + 1, "val_loss": best}


@torch.no_grad()
def predict(arch, model, norm, data, idx, variant, k_nn=20, record=False, drop=None, bs=64, drop_inputs=False):
    """Trả (logits, gate, attention); gate/attention (trung bình head, và lớp cho attention) chỉ khi record và
    arch = gt."""
    outs, gates, attns = [], [], []
    for i in range(0, len(idx), bs):
        lo, gm = forward(arch, model, norm, data, idx[i:i + bs], variant, k_nn, record,
                         None if drop is None else drop[i:i + bs], drop_inputs)
        outs.append(lo)
        if record and arch == "gt":
            attns.append(model.attn_mean())
            if gm is not None:
                gates.append(gm)
    return (torch.cat(outs), torch.cat(gates) if gates else None, torch.cat(attns) if attns else None)


# ---------------------------------------------------------------- phép thử xóa cạnh (faithfulness)
FRACS = [0.01, 0.05, 0.10, 0.20]


def topk_drop(imp, frac, data):
    """imp: n × N × N độ quan trọng → mặt nạ bool n × N × N bỏ top frac cạnh (tam giác trên, đối xứng)."""
    imp = 0.5 * (imp + imp.transpose(1, 2))
    v = imp[:, data.iu[0], data.iu[1]]
    k = max(1, int(round(frac * v.shape[1])))
    m = torch.zeros_like(v).scatter_(1, v.topk(k, 1).indices, 1.0)
    return data.dense_t(m) > 0


def faithfulness(model, norm, data, te_t, yte, classes, variant, gates, attn, zabs, seed, modes=("full", "attn")):
    """Xóa top-k% cặp node theo từng nguồn độ quan trọng, đo lại hiệu năng. Nguồn: gate (nếu có), attention,
    |z| Aim 1/NormNet, ngẫu nhiên. Nguồn nào làm hiệu năng tụt mạnh nhất ở cùng k thì chỉ đúng cạnh mô hình thật
    sự dùng. mode 'attn': chỉ chặn đường attention (mọi lớp, head) — gỡ lỗi 2026-12-14: gần như không đổi dự
    đoán vì hàng FC/MIND trong đặc trưng node vẫn mang thông tin cạnh; mode 'full': chặn attention VÀ xóa cạnh ở
    mọi đầu vào (bias, z, hàng FC/MIND của node) — phép thử chính."""
    idx = torch.as_tensor(te_t, device=te_t.device if torch.is_tensor(te_t) else "cuda")
    base = predict("gt", model, norm, data, idx, variant)[0].softmax(-1).cpu().numpy()
    p_true0 = base[np.arange(len(yte)), yte]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    srcs = {"attn": attn, "zabs": zabs, "random": torch.rand(attn.shape, generator=gen).to(attn.device)}
    if gates is not None:
        srcs["gate"] = gates
    rows = []
    for mode in modes:
        for frac in FRACS:
            for name, imp in srcs.items():
                prob = predict("gt", model, norm, data, idx, variant, drop=topk_drop(imp, frac, data),
                               drop_inputs=(mode == "full"))[0].softmax(-1).cpu().numpy()
                m = cv.metrics(yte, prob, classes)
                rows.append({"mode": mode, "source": name, "frac": frac, "balanced_accuracy": m["balanced_accuracy"],
                             "auc": m["auc"],
                             "p_true_drop": float((p_true0 - prob[np.arange(len(yte)), yte]).mean())})
        m0 = cv.metrics(yte, base, classes)
        rows.append({"mode": mode, "source": "none", "frac": 0.0, "balanced_accuracy": m0["balanced_accuracy"],
                     "auc": m0["auc"], "p_true_drop": 0.0})
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--out", default="gt_debug")
    ap.add_argument("--tasks", default=",".join(cv.TASKS))
    ap.add_argument("--archs", default="gt", help="gt,gcn,gat,bnc,bnt")
    ap.add_argument("--variants", default="", help="mặc định: gt → mọi gl.VARIANTS; gcn/gat/bnc → gl.BASE_SETS")
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-batch", type=int, default=20)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-epochs", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--knn", type=int, default=20, help="số láng giềng FC mỗi node cho GCN/GAT")
    ap.add_argument("--gate-lr-mult", type=float, default=10.0)
    ap.add_argument("--norm-warmup", type=int, default=300)
    ap.add_argument("--norm-lambda", type=float, default=1.0)
    ap.add_argument("--norm-l2", type=float, default=1e-2)
    ap.add_argument("--gt-node", choices=["rows", "local"], default="rows",
                    help="đặc trưng node GT: rows = mALFF/ReHo + hàng FC/MIND; local = chỉ mALFF/ReHo")
    ap.add_argument("--tune", action="store_true", help="chọn hyperparameter bằng inner CV (lưới GRIDS)")
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--grid", default="", help='JSON ghi đè lưới, ví dụ {"gt": {"d": [64], "lr": [1e-3]}}')
    ap.add_argument("--faithfulness", action="store_true", help="phép thử xóa cạnh cho gt (faithfulness.tsv)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--max-folds", type=int, default=0, help="chỉ chạy N fold đầu (gỡ lỗi)")
    a = ap.parse_args()
    tasks, archs = a.tasks.split(","), a.archs.split(",")
    runs = [(ar, v) for ar in archs
            for v in (a.variants.split(",") if a.variants else (gl.VARIANTS if ar == "gt" else gl.BASE_SETS))]
    for ar, v in runs:
        if v not in (gl.VARIANTS if ar == "gt" else gl.BASE_SETS):
            sys.exit(f"Biến thể {v} không hợp lệ cho {ar}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = WORK / "results/aim2" / a.out
    (out / "maps").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ddir = WORK / "datasets" / a.dataset
    s, fc, mind, atlas, meta = nl.load_dataset(ddir)
    alff, reho = np.load(ddir / "alff.npy"), np.load(ddir / "reho.npy")
    ref = (s.group == "cn").to_numpy()
    batch, bmap = nl.merge_batches(s.protocol, s.manufacturer, ref, a.min_batch, phase=s.phase)
    age, fd, sex = s.age.to_numpy(float), s.mean_fd.to_numpy(float), (s.sex == "F").to_numpy(float)
    fc_e, mind_e = nl.edges(fc), nl.edges(mind)
    splits = cv.make_splits(s.group, batch, a.outer, a.repeats, a.seed)
    cv.save_splits(out / "splits.tsv", s.participant_id.to_numpy(), splits)
    key = hashlib.sha1(json.dumps([a.dataset, meta, a.outer, a.repeats, a.seed, a.min_batch],
                                  sort_keys=True, default=str).encode()).hexdigest()[:12]
    cache = None if a.no_cache else WORK / "cache/aim2" / f"{a.dataset}_{key}"
    (out / "config.json").write_text(json.dumps({**vars(a), "device": dev, "dataset_meta": meta,
                                                 "batch_map": bmap, "cache": str(cache)}, indent=2, default=str))
    g = s.group.to_numpy()
    print(f"{len(s)} subject {s.group.value_counts().to_dict()}; {len(splits)} outer fold; device {dev}; "
          f"runs {runs}", flush=True)

    preds, rows, logs, faith, tuning = [], [], [], [], []
    grid_override = json.loads(a.grid) if a.grid else {}
    for si, (r, k, tr, te) in enumerate(splits):
        if a.max_folds and si >= a.max_folds:
            break
        train_cn = tr[ref[tr]]
        Y, M, Z = cached_fold_features(cache, r, k, fc_e, mind_e, age, sex, fd, batch, train_cn,
                                       seed=a.seed + r, atlas=atlas)
        node = node_features(alff, reho, train_cn, tr, batch, age, sex)
        design = nl.Design().fit(age[train_cn], fd[train_cn], batch[train_cn])
        cov = design.X(age, sex, fd, batch)[:, 1:]
        data = FoldData(Y, M, Z, node, cov, tr, dev)
        data.phi = nl.edge_basis(atlas)
        print(f"[r{r} f{k}] dữ liệu fold xong (CN train {len(train_cn)}), {time.time() - t0:.0f} s", flush=True)
        for task in tasks:
            classes = cv.TASKS[task]
            tr_t, te_t = tr[np.isin(g[tr], classes)], te[np.isin(g[te], classes)]
            ytr = np.array([classes.index(v) for v in g[tr_t]])
            yte = np.array([classes.index(v) for v in g[te_t]])
            fit, va, yfit, yva = train_test_split(tr_t, ytr, test_size=a.val_frac, stratify=ytr,
                                                  random_state=a.seed + 100 * r + k)
            te_d = torch.as_tensor(te_t, device=dev)
            for arch, variant in runs:
                t1 = time.time()
                sd = a.seed + 1000 * r + k
                cfg = {}
                if a.tune:
                    cfg, res = tune(arch, variant, data, tr_t, ytr, len(classes), train_cn, a, dev, sd,
                                    grid=grid_override.get(arch))
                    tuning += [{"repeat": r, "fold": k, "task": task, "model": arch, "set": variant, **x}
                               for x in res]
                ac = arch_args(a, arch, cfg)
                model, norm, info = train_model(arch, variant, data, fit, yfit, va, yva, len(classes), train_cn,
                                                ac, dev, seed=sd)
                info = {**info, **cfg}
                lo, gates, attn = predict(arch, model, norm, data, te_d, variant, ac.knn, record=True)
                prob = lo.softmax(-1).cpu().numpy()
                m = cv.metrics(yte, prob, classes)
                rows.append({"repeat": r, "fold": k, "task": task, "set": variant, "model": arch,
                             "best": json.dumps(info), "seconds": round(time.time() - t1, 1), **m})
                logs.append({"repeat": r, "fold": k, "task": task, "model": arch, "variant": variant, **info})
                for i, idx in enumerate(te_t):
                    preds.append({"participant_id": s.participant_id[idx], "repeat": r, "fold": k, "task": task,
                                  "set": variant, "model": arch, "y": int(yte[i]),
                                  **{f"score_{c}": float(prob[i, j]) for j, c in enumerate(classes)}})
                if arch == "gt":
                    # |z| dùng để so khớp với gate (Aim 3): z của chính biến thể (NormNet nếu net), còn lại Aim 1
                    gsrc = gl.VARIANTS[variant][2]
                    zabs = zmap(norm, data, te_d, "net" if gsrc == "net" else "aim1").abs()
                    maps = {}
                    for j, c in enumerate(classes):
                        sel = torch.as_tensor(yte == j, device=dev)
                        if sel.any():
                            maps[f"attn_{c}"] = attn[sel].mean(0).cpu().numpy()[gl.IU]
                            maps[f"zabs_{c}"] = zabs[sel].mean(0).cpu().numpy()[gl.IU]
                            if gates is not None:
                                maps[f"gate_{c}"] = gates[sel].mean(0).cpu().numpy()[gl.IU]
                    np.savez_compressed(out / "maps" / f"r{r}_f{k}_{task}_{variant}.npz", **maps)
                    if a.faithfulness:
                        for fr in faithfulness(model, norm, data, te_d, yte, classes, variant, gates, attn, zabs,
                                               seed=a.seed + 1000 * r + k):
                            faith.append({"repeat": r, "fold": k, "task": task, "set": variant, **fr})
                print(f"  {task:9s} {arch:3s} {variant:10s} bacc {m['balanced_accuracy']:.3f} auc {m['auc']:.3f} "
                      f"(ep {info['best_epoch']}/{info['epochs_run']}, {time.time() - t1:.0f} s)", flush=True)
                del model, norm
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out / "metrics_fold.tsv", sep="\t", index=False, float_format="%.4f")
        pd.DataFrame(preds).to_csv(out / "predictions.tsv", sep="\t", index=False, float_format="%.5g")
        pd.DataFrame(logs).to_csv(out / "train_log.tsv", sep="\t", index=False, float_format="%.4f")
        if tuning:
            pd.DataFrame(tuning).to_csv(out / "tuning.tsv", sep="\t", index=False, float_format="%.4f")
        if faith:
            pd.DataFrame(faith).to_csv(out / "faithfulness.tsv", sep="\t", index=False, float_format="%.4f")
        del data

    sm = cv.summarize(rows, preds)
    sm.to_csv(out / "metrics_summary.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sm[["task", "model", "set", "balanced_accuracy_mean", "balanced_accuracy_sd", "auc_mean"]]
              .round(3).to_string(index=False))
    print(f"→ {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
