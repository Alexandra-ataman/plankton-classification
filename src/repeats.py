"""Повтор первых восьми опытов при тех же разбиениях по сериям."""

import numpy as np
import pandas as pd
import torch

from src.data import CLASSES, TEST_FOLD, load_data, prepare
from src.train import RESULTS, EXPERIMENTS, fit, scores
from src.checks import SEEDS


def repeat_experiments():
    torch.set_num_threads(6)
    df, images = load_data()
    dev = df.loc[df.fold != TEST_FOLD]
    prepared = {flag: np.stack([prepare(images[i], flag) for i in dev.index])
                for flag in [True, False]}
    dev = dev.reset_index(drop=True)
    y = dev.y.to_numpy()
    # Первый запуск и повторы без аугментаций уже посчитаны.
    first = pd.read_csv(RESULTS / "validation.csv")
    lookup = {name: i for i, name in enumerate(CLASSES)}
    first = first.assign(true=first["class"].map(lookup), pred=first.pred.map(lookup), seed=42)
    copies = pd.read_csv(RESULTS / "repeat_answers.csv")
    copies = copies[(copies.strategy == "series") & (copies.seed != 42)]
    columns = ["experiment", "seed", "fold", "file", "true", "pred"]
    parts = [first[columns], copies.assign(experiment="no_aug")[columns]]
    for name in ["partial", "batch8", "batch32", "cnn", "head", "full", "no_filter"]:
        cfg = EXPERIMENTS[name]
        for seed in SEEDS[1:]:
            for k in sorted(dev.fold.unique()):
                tr = np.flatnonzero(dev.fold != k)
                va = np.flatnonzero(dev.fold == k)
                assert set(dev.series[tr]).isdisjoint(dev.series[va])
                # Для сравнения нужна только восьмая эпоха.
                _, _, prob = fit(cfg, prepared[cfg.filtered], y, tr, va, seed + int(k), final=True)
                pred = prob.argmax(1)
                parts.append(pd.DataFrame(dict(experiment=name, seed=seed, fold=k,
                                               file=dev.file[va].values, true=y[va], pred=pred)))
                print(name, seed, k, round(scores(y[va], pred)["macro_f1"], 4), flush=True)
                pd.concat(parts).to_csv(RESULTS / "all_seeds.csv", index=False)


if __name__ == "__main__":
    repeat_experiments()
