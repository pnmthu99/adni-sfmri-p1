#!/usr/bin/env python3
"""Ma trận khoảng cách và nhãn mạng cho 200 parcel Schaefer (tính 1 lần cho atlas, dùng chung mọi subject).

Cách dùng:  python3 02_features/04_atlas_distance.py

Đầu vào:
  $WORK/atlases/schaefer_mni/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv
      tâm parcel (mm, MNI152 FSL 2 mm, số nguyên) từ CBIG (ThomasYeoLab/CBIG, Schaefer2018_LocalGlobal/
      Parcellations/MNI/Centroid_coordinates). Không đọc ảnh subject.
  $WORK/features/parcels.tsv  thứ tự 200 parcel dùng cho FC/MIND/ALFF (kiểm tra tên khớp từng dòng).
Đầu ra ($WORK/features/atlas/):
  centroids.tsv     index, name, hemi, network, x, y, z
  distance.npy      200×200 float32, khoảng cách Euclid giữa tâm parcel (mm), đường chéo 0
  same_network.npy  200×200 bool, 2 parcel cùng mạng (7 mạng Yeo)
  same_hemi.npy     200×200 bool, 2 parcel cùng bán cầu
  network_pair.npy  200×200 int16, mã cặp mạng không thứ tự (0..27), dùng làm biến phân loại cho normative
  network_pairs.tsv code, net_a, net_b
"""
import os
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("WORK", "/home/thupnm/thupnm-wp/adni_work"))
CSV = WORK / "atlases/schaefer_mni/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"
OUT = WORK / "features/atlas"
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def main():
    c = pd.read_csv(CSV)
    c["name"] = c["ROI Name"].str.replace("^7Networks_", "", regex=True)
    parcels = pd.read_csv(WORK / "features/parcels.tsv", sep="\t")
    if len(c) != 200 or list(c["name"]) != list(parcels["name"]):
        bad = [(a, b) for a, b in zip(c["name"], parcels["name"]) if a != b][:5]
        raise SystemExit(f"Tên/thứ tự parcel không khớp parcels.tsv: {bad}")

    xyz = c[["R", "A", "S"]].to_numpy(float)
    d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    hemi = c["name"].str.split("_").str[0].to_numpy()
    net = c["name"].str.split("_").str[1].to_numpy()
    assert set(net) == set(NETS), set(net)
    ni = np.array([NETS.index(n) for n in net])

    pairs = list(combinations_with_replacement(range(len(NETS)), 2))
    code = {p: k for k, p in enumerate(pairs)}
    lo, hi = np.minimum.outer(ni, ni), np.maximum.outer(ni, ni)
    npair = np.vectorize(lambda a, b: code[(a, b)])(lo, hi).astype(np.int16)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"index": parcels["index"], "name": c["name"], "hemi": hemi, "network": net,
                  "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}).to_csv(OUT / "centroids.tsv", sep="\t", index=False)
    np.save(OUT / "distance.npy", d)
    np.save(OUT / "same_network.npy", ni[:, None] == ni[None, :])
    np.save(OUT / "same_hemi.npy", hemi[:, None] == hemi[None, :])
    np.save(OUT / "network_pair.npy", npair)
    pd.DataFrame([(k, NETS[a], NETS[b]) for (a, b), k in code.items()],
                 columns=["code", "net_a", "net_b"]).to_csv(OUT / "network_pairs.tsv", sep="\t", index=False)

    iu = np.triu_indices(200, 1)
    print(f"200 parcel, {len(iu[0])} cạnh. Khoảng cách: min {d[iu].min():.1f}, trung vị {np.median(d[iu]):.1f}, "
          f"max {d[iu].max():.1f} mm. Cùng mạng {np.mean(ni[iu[0]] == ni[iu[1]]):.1%}, "
          f"cùng bán cầu {np.mean(hemi[iu[0]] == hemi[iu[1]]):.1%}. → {OUT}")


if __name__ == "__main__":
    main()
