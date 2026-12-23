"""Девять отдельных запусков с четырьмя поворотами и проверка объединения ответов."""

import pandas as pd
import numpy as np
import torch

from src.train import RESULTS
from src.checks import SEEDS, development, four_views, outer_splits, inner_split, train_fc


def single_heads():
    torch.set_num_threads(6)
    dev, x = development()
    z = four_views(x).mean(0)
    y = torch.tensor(dev.y.to_numpy())
    torch.set_num_threads(1)
    rows = []
    for k, tr, va in outer_splits(dev, "date"):
        a, b = inner_split(dev, tr)
        for trial in range(3):
            for seed in SEEDS:
                start = seed + trial * 300
                n, _, _ = train_fc(z, y, a, start + k, stop_ids=b)
                _, _, snapshots = train_fc(z, y, tr, start + k, keep=(n,))
                out = torch.nn.functional.linear(z[va], *snapshots[n]).numpy()
                t = dev.loc[va, ["file", "day"]].copy()
                t["seed"], t["fold"] = start, k
                t["true"], t["pred"] = y[va].numpy(), out.argmax(1)
                t[["z0", "z1", "z2"]] = out
                rows.append(t)
    pred = pd.concat(rows, ignore_index=True)
    ref = pd.read_csv(RESULTS / "stability.csv")
    for trial in range(3):
        part = pred[pred.seed.isin([seed + trial * 300 for seed in SEEDS])]
        m = part.groupby("file")[["z0", "z1", "z2"]].mean()
        prev = ref[(ref.scheme == "date") & (ref.trial == trial)].set_index("file")
        assert np.array_equal(m.to_numpy().argmax(axis=1), prev.loc[m.index, "pred"])
    pred.to_csv(RESULTS / "single_heads.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    single_heads()
