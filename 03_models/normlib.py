"""Thư viện normative model FC (Aim 1). Dùng lại được trong Aim 2 (fit lại trong mỗi training fold).

Mô hình cho từng cạnh e (19 900 cạnh, tam giác trên 200×200), chỉ học trên CN:

  y_se = FC Fisher z sau ComBat
  ŷ_se = X_s·B_e  +  b_e · m̃_se
    X_s   = [1, tuổi, tuổi², giới, mean FD, dummy batch]  (Ridge nhẹ, hệ số riêng từng cạnh)
    m̃_se  = MIND_se (sau ComBat) đã trừ phần giải thích bởi X (residual hóa theo cùng X)
    b_e   = (Σ_s m̃·r + λ·θᵀφ_e) / (Σ_s m̃² + λ)     ← độ dốc MIND riêng từng cạnh, co về độ dốc chung θᵀφ_e
    φ_e   = [1, khoảng cách, khoảng cách², one-hot cặp mạng]  (khoảng cách + cặp mạng vào mô hình ở đây:
            trung bình FC từng cạnh đã nằm trong hệ số chặn riêng của cạnh, nên chúng quyết định
            MIND ảnh hưởng FC mạnh/yếu tùy cạnh xa/gần, cùng/khác mạng)
    λ = κ·n·mean(var m̃); κ = 0 → độ dốc riêng từng cạnh, κ = ∞ → chỉ độ dốc chung; κ chọn bằng CV trong train.
  z_se = (y_se − ŷ_se) / sd_e,  sd_e = SD residual trên tập train (hiệu chỉnh bậc tự do).

ComBat (neuroHarmonize) học trên CN train, giữ tuổi/giới, áp lên mọi subject; FC và MIND học riêng.
Không có rò rỉ: mọi tham số (ComBat, chuẩn hóa tuổi, B, b, θ, sd, κ) chỉ từ chỉ số train.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

N = 200
IU = np.triu_indices(N, 1)
KAPPAS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]


# ---------- dữ liệu ----------
def load_dataset(path):
    path = Path(path)
    s = pd.read_csv(path / "subjects.tsv", sep="\t", na_values=["n/a"], keep_default_na=False)
    meta = json.loads((path / "meta.json").read_text())
    fc = np.load(path / "fc.npy", mmap_mode="r")
    mind = np.load(path / "mind.npy", mmap_mode="r")
    atlas = Path(meta["atlas_dir"])
    a = {"distance": np.load(atlas / "distance.npy")[IU].astype(float),
         "network_pair": np.load(atlas / "network_pair.npy")[IU].astype(int)}
    return s, fc, mind, a, meta


def edges(mats):
    return np.asarray(mats)[:, IU[0], IU[1]].astype(np.float64)


def fisher_z(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def to_matrix(v, diag=np.nan):
    m = np.full((N, N), diag, dtype=np.float32)
    m[IU] = v
    m[(IU[1], IU[0])] = v
    return m


def merge_batches(protocol, manufacturer, ref_mask, min_n=20, phase=None):
    """Batch = protocol (hoặc protocol|phase nếu truyền phase: ADNI3 Siemens MB ~10 phút vs ADNI4 ~5 phút).
    Lớp có < min_n subject tham chiếu (CN) gộp vào lớp lớn nhất (đủ min_n) ưu tiên: cùng hãng + cùng phase →
    cùng hãng → lớp lớn nhất. Quyết định trên toàn bộ CN của dataset (chỉ dùng biến protocol, không dùng nhãn)."""
    protocol = pd.Series(protocol).astype(str).to_numpy()
    manufacturer = pd.Series(manufacturer).astype(str).to_numpy()
    ph = pd.Series(phase).astype(str).to_numpy() if phase is not None else np.full(len(protocol), "")
    label = np.array([f"{p}|{x}" if x else p for p, x in zip(protocol, ph)])
    cnt = pd.Series(label[ref_mask]).value_counts()
    big = [p for p in cnt.index if cnt[p] >= min_n] or [cnt.index[0]]
    man_of = {lab: manufacturer[label == lab][0] for lab in np.unique(label)}
    ph_of = {lab: ph[label == lab][0] for lab in np.unique(label)}
    mapping = {}
    for p in np.unique(label):
        if p in big:
            mapping[p] = p
            continue
        cands = ([b for b in big if man_of[b] == man_of[p] and ph_of[b] == ph_of[p]]
                 or [b for b in big if man_of[b] == man_of[p]] or big)
        mapping[p] = max(cands, key=lambda b: cnt.get(b, 0))
    return np.array([mapping[p] for p in label]), mapping


# ---------- ComBat ----------
class Combat:
    """neuroHarmonize learn/apply; bỏ qua (identity) nếu tập train chỉ có 1 batch. NaN → bù trung bình train
    trước ComBat rồi trả lại NaN."""

    def fit(self, Y, batch, age, sex):
        self.mean = np.nanmean(Y, 0)
        self.sites = np.unique(batch)
        self.model = None
        if len(self.sites) < 2:
            return self
        from neuroHarmonize import harmonizationLearn
        self.model, _ = harmonizationLearn(self._fill(Y), self._covars(batch, age, sex))
        return self

    def transform(self, Y, batch, age, sex):
        if self.model is None:
            return Y.copy()
        unseen = set(np.unique(batch)) - set(self.sites)
        if unseen:
            raise ValueError(f"Batch {unseen} không có trong tập train ComBat")
        from neuroHarmonize import harmonizationApply
        out = harmonizationApply(self._fill(Y), self._covars(batch, age, sex), self.model)
        out[np.isnan(Y)] = np.nan
        return out

    def _fill(self, Y):
        return np.where(np.isnan(Y), self.mean, Y)

    @staticmethod
    def _covars(batch, age, sex):
        return pd.DataFrame({"SITE": np.asarray(batch, str), "AGE": np.asarray(age, float),
                             "SEX": np.asarray(sex, float)})


# ---------- design ----------
@dataclass
class Design:
    batches: list = field(default_factory=list)
    age_mu: float = 0.0
    age_sd: float = 1.0
    fd_mu: float = 0.0
    fd_sd: float = 1.0

    def fit(self, age, fd, batch):
        self.age_mu, self.age_sd = float(np.mean(age)), float(np.std(age) or 1.0)
        self.fd_mu, self.fd_sd = float(np.mean(fd)), float(np.std(fd) or 1.0)
        self.batches = sorted(np.unique(batch))
        return self

    def X(self, age, sex, fd, batch):
        a = (np.asarray(age, float) - self.age_mu) / self.age_sd
        f = (np.asarray(fd, float) - self.fd_mu) / self.fd_sd
        cols = [np.ones_like(a), a, a ** 2 - 1, np.asarray(sex, float) - 0.5, f]
        cols += [(np.asarray(batch) == b).astype(float) - 0.0 for b in self.batches[1:]]
        return np.column_stack(cols)


def ridge(X, Y, alpha=1.0):
    """Ridge nhiều đầu ra, không phạt hệ số chặn (cột 0). Trả B (p × E)."""
    P = alpha * np.eye(X.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + P, X.T @ Y)


def edge_basis(atlas):
    d = (atlas["distance"] - 80.0) / 30.0
    npair = atlas["network_pair"]
    oh = (npair[:, None] == np.arange(npair.max() + 1)[None, :]).astype(float)
    return np.column_stack([d, d ** 2, oh])          # one-hot đủ hạng → không cần cột 1 riêng


# ---------- normative model ----------
class FCNormative:
    def __init__(self, atlas, kappa="cv", alpha=1.0, use_mind=True, combat=True, inner_folds=5, seed=0):
        self.phi = edge_basis(atlas)
        self.kappa, self.alpha, self.use_mind, self.combat = kappa, alpha, use_mind, combat
        self.inner_folds, self.seed = inner_folds, seed

    # --- các bước trên dữ liệu đã ComBat ---
    def _stats(self, X, Y, M):
        B = ridge(X, Y, self.alpha)
        R = Y - X @ B
        if not self.use_mind:
            return dict(B=B, R=R)
        Bm = ridge(X, M, self.alpha)
        Mr = M - X @ Bm
        Smm, Smr = (Mr ** 2).sum(0), (Mr * R).sum(0)
        # độ dốc chung θ (bình phương tối thiểu gộp mọi cạnh): Σ_e Smm φφᵀ θ = Σ_e Smr φ
        A = (self.phi * Smm[:, None]).T @ self.phi + 1e-6 * np.eye(self.phi.shape[1])
        theta = np.linalg.solve(A, self.phi.T @ Smr)
        return dict(B=B, Bm=Bm, R=R, Mr=Mr, Smm=Smm, Smr=Smr, pooled=self.phi @ theta, theta=theta,
                    lam_unit=float(Smm.mean()))

    @staticmethod
    def _slope(st, kappa):
        if np.isinf(kappa):
            return st["pooled"]
        lam = kappa * st["lam_unit"]
        return (st["Smr"] + lam * st["pooled"]) / (st["Smm"] + lam)

    def _pick_kappa(self, X, Y, M):
        from sklearn.model_selection import KFold
        sse = np.zeros(len(KAPPAS))
        for tr, te in KFold(self.inner_folds, shuffle=True, random_state=self.seed).split(X):
            st = self._stats(X[tr], Y[tr], M[tr])
            Rte = Y[te] - X[te] @ st["B"]
            Mte = M[te] - X[te] @ st["Bm"]
            for k, kap in enumerate(KAPPAS):
                sse[k] += ((Rte - Mte * self._slope(st, kap)) ** 2).sum()
        self.inner_sse = dict(zip(map(str, KAPPAS), sse.tolist()))
        return KAPPAS[int(np.argmin(sse))]

    def fit(self, fc_e, mind_e, age, sex, fd, batch):
        """fc_e, mind_e: n × E (FC là Pearson r, chưa Fisher z). Chỉ truyền vào subject train (CN)."""
        Y0 = fisher_z(fc_e)
        self.cb_fc = Combat().fit(Y0, batch, age, sex) if self.combat else None
        Y = self.cb_fc.transform(Y0, batch, age, sex) if self.combat else Y0
        M = None
        if self.use_mind:
            self.cb_mind = Combat().fit(mind_e, batch, age, sex) if self.combat else None
            M = self.cb_mind.transform(mind_e, batch, age, sex) if self.combat else mind_e
        self.design = Design().fit(age, fd, batch)
        X = self.design.X(age, sex, fd, batch)
        Y = np.where(np.isnan(Y), np.nanmean(Y, 0), Y)
        if self.use_mind:
            self.kappa_ = self._pick_kappa(X, Y, M) if self.kappa == "cv" else float(self.kappa)
        st = self._stats(X, Y, M)
        self.B = st["B"]
        R = st["R"]
        if self.use_mind:
            self.Bm, self.theta = st["Bm"], st["theta"]
            self.b = self._slope(st, self.kappa_)
            self.b_edge, self.b_pooled = self._slope(st, 0.0), st["pooled"]
            R = R - st["Mr"] * self.b
        dof = max(len(Y) - X.shape[1] - (1 if self.use_mind else 0), 1)
        self.sd = np.sqrt((R ** 2).sum(0) / dof)
        self.y_mean_train = Y.mean(0)
        return self

    def harmonize(self, fc_e, mind_e, age, sex, batch):
        Y0 = fisher_z(fc_e)
        Y = self.cb_fc.transform(Y0, batch, age, sex) if self.combat else Y0
        M = None
        if self.use_mind:
            M = self.cb_mind.transform(mind_e, batch, age, sex) if self.combat else mind_e
        return Y, M

    def predict(self, fc_e, mind_e, age, sex, fd, batch, slope=None):
        """Trả (y quan sát đã ComBat, ŷ kỳ vọng, z). slope: ghi đè độ dốc MIND (để so sánh biến thể)."""
        Y, M = self.harmonize(fc_e, mind_e, age, sex, batch)
        X = self.design.X(age, sex, fd, batch)
        yhat = X @ self.B
        if self.use_mind:
            yhat = yhat + (M - X @ self.Bm) * (self.b if slope is None else slope)
        return Y, yhat, (Y - yhat) / self.sd


# ---------- dùng trong Aim 2: normative fit lại trong mỗi outer training fold ----------
def fold_features(fc_e, mind_e, age, sex, fd, batch, train_cn, inner_k=5, seed=0, **kw):
    """Đặc trưng cạnh cho MỌI subject khi chỉ được học trên CN của outer train (train_cn: chỉ số).

    Trả (Y, M, Z), mỗi cái n × E float32:
      Y = FC Fisher z sau ComBat, M = MIND sau ComBat (ComBat học trên train_cn, giữ tuổi/giới)
      Z = residual chuẩn hóa. CN trong train_cn nhận z out-of-fold (cross-fit inner_k fold trong train_cn) để
          phân phối z của CN train giống CN test; mọi subject khác (bệnh trong train, mọi subject test)
          nhận z từ model học trên toàn bộ train_cn.
    Không dùng nhãn của subject ngoài train_cn; không dùng dữ liệu test."""
    from sklearn.model_selection import KFold, StratifiedKFold
    a = lambda idx: (fc_e[idx], mind_e[idx], age[idx], sex[idx], fd[idx], batch[idx])  # noqa: E731
    allidx = np.arange(len(fc_e))
    full = FCNormative(kw.pop("atlas"), seed=seed, **kw)
    atlas_phi = full.phi
    full.fit(*a(train_cn))
    Y, yhat, Z = full.predict(*a(allidx))
    M = full.harmonize(fc_e, mind_e, age, sex, batch)[1] if full.use_mind else None
    try:
        sp = list(StratifiedKFold(inner_k, shuffle=True, random_state=seed).split(train_cn, batch[train_cn]))
    except ValueError:
        sp = list(KFold(inner_k, shuffle=True, random_state=seed).split(train_cn))
    for tr, te in sp:
        m = FCNormative.__new__(FCNormative)
        m.__dict__.update({k: v for k, v in full.__dict__.items() if k in
                           ("kappa", "alpha", "use_mind", "combat", "inner_folds", "seed")})
        m.phi = atlas_phi
        m.fit(*a(train_cn[tr]))
        Z[train_cn[te]] = m.predict(*a(train_cn[te]))[2]
    f32 = lambda x: None if x is None else x.astype(np.float32)  # noqa: E731
    return f32(Y), f32(M), f32(Z)
