"""Aim 2 – Graph Transformer trên graph 200 parcel: edge-biased (Aim 2 cũ, baseline) và deviation-gated (hướng 1).

Chung: node = parcel; đặc trưng node = [ALFF chuẩn hóa, ReHo, hàng FC, (hàng MIND)] → Linear + embedding vị trí
parcel (học được). L lớp Transformer pre-LN; điểm attention mỗi head h, cặp (i, j):

  score_hij = q_i·k_j/√d  +  bias_h(e_ij)  +  log g_hij
    bias_h(e_ij) = EdgeMLP([FC, MIND, (z)]_ij)          ← kênh cạnh cộng vào attention (Graphormer)
    g_hij       = σ(GateMLP([z, |z|]_ij)) ∈ (0, 1)      ← gate theo độ lệch normative (chỉ ở biến thể gate)
  α = softmax_j(score)  ⇔  α_ij ∝ g_ij·exp(q·k + bias): gate nhân vào attention, g → 0 tắt hẳn cạnh, q·k không
  kéo lại được. Bias và gate dùng chung cho mọi lớp (ít tham số). Readout: trung bình node → MLP → lớp.

z lấy từ:
  - normative Aim 1 cố định (normlib.fold_features, Ridge + ComBat học trên CN của outer train), hoặc
  - NormNet trong mạng: μ_se = a_e + (cov_s·W)_e + b_e·(m_se − m̄_e), b_e = MLP(φ_e) + δ_e, σ_e riêng cạnh;
    học bằng NLL Gauss CHỈ trên CN train; z = (y − μ)/σ đi vào gate qua .detach() (stop-gradient: loss phân loại
    không kéo "chuẩn" lệch về phía nhãn). CN train nhận z TRONG MẪU (không cross-fit như Aim 1): SD z của CN train
    nhỏ hơn CN test khoảng p/(2n) với p ≈ 15 tham số/cạnh — gỡ lỗi 96 CN train: 1.00 vs 1.10; với ~500 CN train
    còn ~2%. Nếu vẫn lệch nhiều khi đủ CN thì thêm cross-fit cho NormNet.

Biến thể (ablation, PROJECT_SUMMARY mục Aim 2):
  fc          node [ALFF, ReHo, FC]        bias [FC]
  fc_mind     node + hàng MIND             bias [FC, MIND]
  z_bias      như fc_mind                  bias [FC, MIND, z_Aim1]              ← Aim 2 cũ (edge-biased)
  z_gate      như fc_mind                  bias [FC, MIND] + gate(z_Aim1)       ← hướng 1, normative cố định
  z_gate_net  như fc_mind                  bias [FC, MIND] + gate(z_NormNet)    ← hướng 1, normative trong mạng
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 200
IU = np.triu_indices(N, 1)

VARIANTS = {
    #            node MIND, bias kênh,            gate nguồn
    "fc":         (False, ["Y"],            None),
    "fc_mind":    (True,  ["Y", "M"],       None),
    "z_bias":     (True,  ["Y", "M", "Z"],  None),
    "z_gate":     (True,  ["Y", "M"],       "aim1"),
    "z_gate_net": (True,  ["Y", "M"],       "net"),
}


def dense(v, device):
    """n × E (tam giác trên) → n × N × N đối xứng, đường chéo 0 (torch float32)."""
    v = torch.as_tensor(np.asarray(v, np.float32), device=device)
    out = torch.zeros(v.shape[0], N, N, device=device)
    iu = torch.as_tensor(np.stack(IU), device=device)
    out[:, iu[0], iu[1]] = v
    out[:, iu[1], iu[0]] = v
    return out


# ---------------------------------------------------------------- mô hình
class EdgeMLP(nn.Module):
    def __init__(self, c_in, heads, hidden=16, out_bias=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_in, hidden), nn.GELU(), nn.Linear(hidden, heads))
        nn.init.constant_(self.net[-1].bias, out_bias)

    def forward(self, e):                       # B × N × N × C → B × H × N × N
        return self.net(e).permute(0, 3, 1, 2)


class Layer(nn.Module):
    def __init__(self, d, heads, dropout, attn_dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop, self.adrop = nn.Dropout(dropout), nn.Dropout(attn_dropout)
        self.last_attn = None

    def forward(self, x, bias=None, loggate=None, record=False, drop=None):
        B = x.shape[0]
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if bias is not None:
            s = s + bias
        if loggate is not None:
            s = s + loggate
        if drop is not None:                              # phép thử xóa cạnh (faithfulness): True = bỏ cặp (i, j)
            s = s.masked_fill(drop[:, None], float("-inf"))
        a = s.softmax(-1)
        if record:
            self.last_attn = a.mean(1).detach()          # B × N × N, trung bình head
        o = (self.adrop(a) @ v).transpose(1, 2).reshape(B, N, -1)
        x = x + self.drop(self.o(o))
        return x + self.drop(self.ffn(self.ln2(x)))


class GraphTransformer(nn.Module):
    def __init__(self, node_in, bias_ch, gate, n_classes, d=64, heads=4, layers=3, dropout=0.2,
                 attn_dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(node_in, d))
        self.pos = nn.Parameter(0.02 * torch.randn(N, d))
        self.bias = EdgeMLP(bias_ch, heads) if bias_ch else None
        # gate khởi tạo σ(0) = 0.5 (vùng gradient lớn nhất; σ(2) ≈ 0.88 thì gate gần như không học được)
        self.gate = EdgeMLP(2, heads, hidden=8, out_bias=0.0) if gate else None
        self.layers = nn.ModuleList([Layer(d, heads, dropout, attn_dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, node, ebias=None, z=None, record=False, drop=None):
        x = self.inp(node) + self.pos
        b = self.bias(ebias) if self.bias is not None else None
        lg = None
        if self.gate is not None:
            z = z.clamp(-6, 6)
            lg = F.logsigmoid(self.gate(torch.stack([z, z.abs()], -1)))
        for layer in self.layers:
            x = layer(x, b, lg, record, drop)
        out = self.head(self.ln(x).mean(1))
        return out, (lg.exp().mean(1).detach() if (record and lg is not None) else None)

    def attn_mean(self):
        """Attention trung bình head và lớp của lần forward record=True gần nhất (B × N × N)."""
        return torch.stack([layer.last_attn for layer in self.layers]).mean(0)


class NormNet(nn.Module):
    """Normative trong mạng (xem docstring module). Đầu vào theo vector cạnh E; chỉ học trên CN."""

    def __init__(self, phi, n_cov, y_mean, y_sd, m_mean):
        super().__init__()
        E = phi.shape[0]
        self.register_buffer("phi", torch.as_tensor(phi, dtype=torch.float32))
        self.register_buffer("m_mean", torch.as_tensor(m_mean, dtype=torch.float32))
        self.a = nn.Parameter(torch.as_tensor(y_mean, dtype=torch.float32).clone())
        self.logsig = nn.Parameter(torch.log(torch.as_tensor(y_sd, dtype=torch.float32)).clone())
        self.W = nn.Parameter(torch.zeros(n_cov, E))
        self.delta = nn.Parameter(torch.zeros(E))
        self.slope = nn.Sequential(nn.Linear(phi.shape[1], 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, cov, m):
        b = self.slope(self.phi).squeeze(-1) + self.delta
        mu = self.a + cov @ self.W + b * (m - self.m_mean)
        return mu, self.logsig.expand_as(mu)

    def nll(self, y, cov, m, mask=None):
        mu, ls = self(cov, m)
        r = 0.5 * ((y - mu) / ls.exp()) ** 2 + ls
        return r[mask].mean() if mask is not None else r.mean()

    def penalty(self):
        return self.W.pow(2).mean() + self.delta.pow(2).mean()

    @torch.no_grad()
    def z(self, y, cov, m):
        mu, ls = self(cov, m)
        return (y - mu) / ls.exp()


# ---------------------------------------------------------------- baseline graph cổ điển
# Bộ đặc trưng (giống baseline LR/SVM): fc | fc_mind | fc_mind_z. GCN/GAT: node = [mALFF, ReHo, hàng của từng
# ma trận trong bộ], đồ thị = k láng giềng FC mạnh nhất mỗi node (đối xứng hóa, nhị phân). BrainNetCNN: các ma
# trận trong bộ là kênh ảnh N × N (Kawahara 2017: E2E → E2N → N2G).
BASE_SETS = {"fc": ["Y"], "fc_mind": ["Y", "M"], "fc_mind_z": ["Y", "M", "Z"]}


def knn_adj(fc, k=20):
    """fc: B × N × N → kề nhị phân đối xứng (k cạnh FC lớn nhất mỗi node) + vòng tự thân."""
    f = fc.clone()
    f.diagonal(dim1=1, dim2=2).fill_(float("-inf"))
    idx = f.topk(k, -1).indices
    A = torch.zeros_like(fc).scatter_(-1, idx, 1.0)
    A = ((A + A.transpose(1, 2)) > 0).float()
    return A + torch.eye(N, device=fc.device)


class DenseGCN(nn.Module):
    def __init__(self, node_in, n_classes, d=64, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(node_in, d))
        self.lins = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, node, A):
        dinv = A.sum(-1).clamp(min=1).rsqrt()
        An = dinv[:, :, None] * A * dinv[:, None, :]
        x = self.inp(node)
        for lin in self.lins:
            x = x + self.drop(F.gelu(An @ lin(x)))
        return self.head(x.mean(1))


class DenseGAT(nn.Module):
    def __init__(self, node_in, n_classes, d=64, heads=4, layers=2, dropout=0.3):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(node_in, d))
        self.W = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(layers)])
        self.a_src = nn.ParameterList([nn.Parameter(0.1 * torch.randn(heads, self.dh)) for _ in range(layers)])
        self.a_dst = nn.ParameterList([nn.Parameter(0.1 * torch.randn(heads, self.dh)) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, node, A):
        B = node.shape[0]
        x = self.inp(node)
        for W, asrc, adst in zip(self.W, self.a_src, self.a_dst):
            h = W(x).view(B, N, self.h, self.dh)
            e = (h * asrc).sum(-1).transpose(1, 2)[..., :, None] + (h * adst).sum(-1).transpose(1, 2)[..., None, :]
            e = F.leaky_relu(e, 0.2).masked_fill(A[:, None] == 0, float("-inf"))
            att = self.drop(e.softmax(-1))                          # B × H × N × N
            o = (att @ h.transpose(1, 2)).transpose(1, 2).reshape(B, N, -1)
            x = x + self.drop(F.elu(o))
        return self.head(x.mean(1))


class BrainNetCNN(nn.Module):
    def __init__(self, c_in, n_classes, dropout=0.5):
        super().__init__()
        self.e2e1 = nn.ModuleList([nn.Conv2d(c_in, 32, (1, N)), nn.Conv2d(c_in, 32, (N, 1))])
        self.e2e2 = nn.ModuleList([nn.Conv2d(32, 32, (1, N)), nn.Conv2d(32, 32, (N, 1))])
        self.e2n = nn.Conv2d(32, 64, (1, N))
        self.n2g = nn.Conv2d(64, 256, (N, 1))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.LeakyReLU(0.33), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    @staticmethod
    def _e2e(convs, x):
        return convs[0](x) + convs[1](x)                         # B×F×N×1 + B×F×1×N → B×F×N×N

    def forward(self, x):                                        # x: B × C × N × N
        act = lambda t: F.leaky_relu(t, 0.33)  # noqa: E731
        x = act(self._e2e(self.e2e1, x))
        x = act(self._e2e(self.e2e2, x))
        x = self.drop(act(self.e2n(x)))                          # B × 64 × N × 1
        x = self.drop(act(self.n2g(x)))                          # B × 256 × 1 × 1
        return self.head(x.flatten(1))


class BNT(nn.Module):
    """Brain Network Transformer (Kan và cs., NeurIPS 2022): node = hàng FC (ở đây: hàng của các ma trận trong bộ
    đặc trưng + mALFF/ReHo, chiếu về d_model = N như bản gốc), Transformer encoder chuẩn (không bias cạnh, không
    mã vị trí), OCRead: gán mềm node vào K tâm cụm khởi tạo trực chuẩn, z_k = Σ_i p_ik·h_i → giảm chiều (8) →
    nối K cụm → MLP. Theo cấu hình mặc định của mã gốc: 2 lớp, 4 head, FFN 1024, K = 10."""

    def __init__(self, node_in, n_classes, d_model=N, heads=4, layers=2, ffn=1024, clusters=10, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(node_in, d_model)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, heads, ffn, dropout, batch_first=True), layers)
        c = torch.empty(clusters, d_model)
        nn.init.orthogonal_(c)
        self.centers = nn.Parameter(c)
        self.reduce = nn.Sequential(nn.Linear(d_model, 8), nn.LeakyReLU())
        self.head = nn.Sequential(nn.Linear(clusters * 8, 256), nn.LeakyReLU(), nn.Linear(256, 32), nn.LeakyReLU(),
                                  nn.Linear(32, n_classes))

    def forward(self, node):
        h = self.enc(self.inp(node))                                   # B × N × d
        p = (h @ self.centers.T).softmax(-1)                           # B × N × K
        zc = p.transpose(1, 2) @ h                                     # B × K × d
        return self.head(self.reduce(zc).flatten(1))
