"""Проверяю батч 8 на тех же днях и с теми же seed, что и замороженную сеть."""

import numpy as np
import pandas as pd
import torch

from src.data import ROOT, TEST_FOLD, load_data, prepare
from src.train import RESULTS, EXPERIMENTS, EPOCHS, fit, tensor, sample_epochs
from src.checks import SEEDS, outer_splits


@torch.no_grad()
def raw_scores(model, images):
    model.eval()
    return torch.cat([model(x) for x in tensor(images).split(32)]).numpy()


def batch8_input():
    torch.set_num_threads(6)
    df, images = load_data()
    dev = df.loc[df.fold != TEST_FOLD].copy()
    assert len(dev) == 560 and dev.file.is_unique
    assert set(dev.series).isdisjoint(df.loc[df.fold == TEST_FOLD, "series"])
    cfg = EXPERIMENTS["batch8"]
    assert cfg.batch == 8 and cfg.mode == "partial" and cfg.aug and cfg.filtered and EPOCHS == 8
    x = np.stack([prepare(images[i], cfg.filtered) for i in dev.index])
    dev["day"] = dev.series.str.split("_").str[2].astype(int)
    return cfg, dev.reset_index(drop=True), x


def run_batch8_days(trials=(0, 1, 2)):
    cfg, dev, x = batch8_input()
    y = dev.y.to_numpy()
    RESULTS.mkdir(exist_ok=True)
    for trial in trials:
        rows, curves = [], []
        for k, tr, va in outer_splits(dev, "date"):
            assert not set(dev.day[tr]) & set(dev.day[va])
            for start in SEEDS:
                seed = start + 300 * trial
                s = seed + k
                assert set(np.concatenate(sample_epochs(tr, y, s))) == set(tr)

                def observe(epoch, model):
                    # Наблюдаю за обучением. Эти оценки не использую для выбора эпохи.
                    if epoch not in (4, 6, 8):
                        return
                    part = dev[["file", "y"]].rename(columns={"y": "true"}).copy()
                    part["seed"], part["epoch"], part["fold"] = seed, epoch, k
                    part["validation"] = dev.index.isin(va)
                    part[["z0", "z1", "z2"]] = raw_scores(model, x)
                    curves.append(part)

                # Во всех опытах оцениваю восьмую эпоху. На проверке нет случайных преобразований.
                net, _, prob = fit(cfg, x, y, tr, va, s, final=True,
                                   observe=observe if trial == 0 else None)
                z = raw_scores(net, x[va])
                assert np.array_equal(prob.argmax(1), z.argmax(1))
                part = dev.loc[va, ["file", "day"]].copy()
                part["fold"], part["seed"] = k, seed
                part["true"], part["pred"] = y[va], z.argmax(1)
                if trial == 0:
                    train_z = raw_scores(net, x[tr])
                    part["train_size"] = len(tr)
                    part["train_errors"] = int((train_z.argmax(1) != y[tr]).sum())
                    for delta, prefix in [(-8, "minus"), (8, "plus")]:
                        shifted = np.clip(x[va].astype("float32") + delta, 0, 255)
                        part[[prefix + str(i) for i in range(3)]] = raw_scores(net, shifted)

                    # Для проверки устойчивости поворачиваю только отложенные кадры.
                    for turns in (1, 2, 3):
                        rotated = np.rot90(x[va], turns, axes=(1, 2))
                        cols = [f"r{90 * turns}_{i}" for i in range(3)]
                        part[cols] = raw_scores(net, rotated)
                part[["z0", "z1", "z2"]] = z
                rows.append(part)
                print("Группа", k, "seed", seed, "ошибок", sum(part.pred != part.true),
                      "из", len(va), flush=True)
        out = pd.concat(rows, ignore_index=True)
        assert len(out) == 560 * len(SEEDS) and not out.duplicated(["seed", "file"]).any()
        assert out.groupby("day").fold.nunique().eq(1).all()
        dest = "batch8_days.csv" if trial == 0 else f"batch8_extra_{trial}.csv"
        out.to_csv(RESULTS / dest, index=False, float_format="%.9g")
        if trial == 0:
            pd.concat(curves).to_csv(RESULTS / "batch8_progress.csv", index=False, float_format="%.9g")


def save_batch8():
    cfg, dev, x = batch8_input()
    y = dev.y.to_numpy()
    ids = np.arange(len(dev))
    states = []
    for seed in SEEDS:
        assert set(np.concatenate(sample_epochs(ids, y, seed))) == set(ids)
        net, _, _ = fit(cfg, x, y, ids, np.array([], dtype=int), seed, final=True)
        states.append(net.state_dict())
    torch.save({"states": states, "seeds": SEEDS, "experiment": "batch8"}, ROOT / "batch8.pt")


if __name__ == "__main__":
    save_batch8()
