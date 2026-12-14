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

    def forward(self, x, bias=None, loggate=None, record=False):
        B = x.shape[0]
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if bias is not None:
            s = s + bias
        if loggate is not None:
            s = s + loggate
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

    def forward(self, node, ebias=None, z=None, record=False):
        x = self.inp(node) + self.pos
        b = self.bias(ebias) if self.bias is not None else None
        lg = None
        if self.gate is not None:
            z = z.clamp(-6, 6)
            lg = F.logsigmoid(self.gate(torch.stack([z, z.abs()], -1)))
        for layer in self.layers:
            x = layer(x, b, lg, record)
        out = self.head(self.ln(x).mean(1))
        return out, (lg.exp().mean(1).detach() if (record and lg is not None) else None)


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
