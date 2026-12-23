"""Проверка настроек последнего слоя и ошибок на внешних частях."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from src.data import CLASSES
from src.train import RESULTS, scores
from src.checks import (SEEDS, HEAD_STEPS, development, four_views, outer_splits, inner_split,
                    train_fc, average_fc)

# Для сравнения меняю только один параметр. Основной опыт оставила первым.
SETTINGS = [(0.003, 0.01), (0.001, 0.01), (0.01, 0.01),
            (0.003, 0.0), (0.003, 0.0001), (0.003, 0.1)]


def fc_comparison(dev, views):
    torch.set_num_threads(1)
    z = views.mean(0)
    y = torch.tensor(dev.y.values)
    rows, curves, choices, answers_at_steps = [], [], [], []
    for scheme in ("series", "date"):
        for k, tr, va in outer_splits(dev, scheme):
            a, b = inner_split(dev, tr)
            for lr, decay in SETTINGS:
                cfg = dict(lr=lr, decay=decay)
                params = dict(strategy=scheme, fold=k, **cfg)
                states, path = [], []
                for seed in SEEDS:
                    n, trace, _ = train_fc(z, y, a, seed + k, stop_ids=b, **cfg)
                    choices.append(dict(**params, seed=seed, chosen=n, stop=trace[-1]["step"]))
                    # Дополнительные шаги нужны только для графика. В выбор шага не входят.
                    keep = range(1, HEAD_STEPS + 1) if (lr, decay) == SETTINGS[0] else (n,)
                    _, _, weights = train_fc(z, y, tr, seed + k, keep=keep, **cfg)
                    states.append(weights[n])
                    path.append(weights)
                logits = F.linear(z[va], *average_fc(states))
                probs = logits.softmax(1)
                loss = F.cross_entropy(logits, y[va], reduction="none")
                rows.append(pd.DataFrame(dict(file=dev.file[va].values, true=y[va].numpy(),
                    pred=logits.argmax(1).numpy(), confidence=probs.max(1).values.numpy(),
                    loss=loss.numpy(), **params)))
                if (lr, decay) != SETTINGS[0]:
                    continue
                for step in range(1, HEAD_STEPS + 1):
                    avg = average_fc([w[step] for w in path])
                    result = F.linear(z, *avg)
                    losses = F.cross_entropy(result, y, reduction="none").numpy()
                    curves.append(dict(strategy=scheme, fold=k, step=step, n_val=len(va),
                                       train_ce=losses[tr].mean(), val_ce=losses[va].mean()))
                    answers_at_steps.append(dict(strategy=scheme, step=step, ids=va,
                                                 pred=result[va].argmax(1).numpy()))
    pd.DataFrame(choices).to_csv(RESULTS / "settings_steps.csv", index=False)
    all_answers = pd.concat(rows, ignore_index=True)
    all_answers.to_csv(RESULTS / "settings_answers.csv", index=False)
    summary = []
    for key, g in all_answers.groupby(["strategy", "lr", "decay"], sort=False):
        assert len(g) == len(dev) and set(g.file) == set(dev.file)
        summary.append(dict(strategy=key[0], lr=key[1], decay=key[2], ce=g.loss.mean(),
                            **scores(g.true, g.pred)))
    pd.DataFrame(summary).to_csv(RESULTS / "settings.csv", index=False)
    table = pd.DataFrame(curves)
    table.to_csv(RESULTS / "fc_outer_history.csv", index=False)
    trend = []
    for (scheme, step), part in table.groupby(["strategy", "step"]):
        pred = np.full(len(dev), -1)
        for row in answers_at_steps:
            if row["strategy"] == scheme and row["step"] == step:
                pred[row["ids"]] = row["pred"]
        assert (pred >= 0).all()
        trend.append(dict(strategy=scheme, step=step, train_ce=part.train_ce.mean(),
                          val_ce=part.val_ce.mean(), pooled_ce=np.average(part.val_ce, weights=part.n_val),
                          **scores(y.numpy(), pred)))
    pd.DataFrame(trend).to_csv(RESULTS / "fc_trend.csv", index=False)


def false_positives(t):
    # Для каждого класса отдельно считаю его положительным.
    matrix = confusion_matrix(t.true, t.pred, labels=[0, 1, 2])
    rows = []
    for i, label in enumerate(CLASSES):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i].sum() - tp
        tn = len(t) - tp - fp - fn
        rows.append(dict(label=label, TP=tp, FP=fp, FN=fn, TN=tn, precision=tp/(tp+fp),
                         recall=tp/(tp+fn), FPR=fp/(tn+fp)))
    return pd.DataFrame(rows).set_index("label")


def more_splits(dev, views):
    # Все дополнительные проверки провожу с теми же настройками последнего слоя.
    torch.set_num_threads(1)
    z = views.mean(0)
    y = torch.tensor(dev.y.values)
    rows = []

    def evaluate(scheme, trial, folds, seeds):
        pred = np.full(len(dev), -1)
        for k, tr, va in folds:
            assert set(dev.series[tr]).isdisjoint(dev.series[va])
            if scheme in ("date", "individual"):
                assert set(dev.day[tr]).isdisjoint(dev.day[va])
            assert (pred[va] == -1).all()
            a, b = inner_split(dev, tr)
            states = []
            for seed in seeds:
                n, _, _ = train_fc(z, y, a, seed + k, stop_ids=b)
                _, _, w = train_fc(z, y, tr, seed + k, keep=(n,))
                states.append(w[n])
            pred[va] = F.linear(z[va], *average_fc(states)).argmax(1).numpy()
        assert (pred >= 0).all()
        rows.append(pd.DataFrame(dict(scheme=scheme, trial=trial, file=dev.file,
                                      true=dev.y, pred=pred)))

    for scheme in ("series", "date"):
        folds = list(outer_splits(dev, scheme))
        for trial in range(6):
            seeds = [s + 300 * trial for s in SEEDS]
            evaluate(scheme, trial, folds, seeds)

    # Сохраняю смещение seed для каждого дня. Раньше группа 0 объединяла девять дней.
    rare = sorted(dev.day[dev.y != 1].unique())
    numbers = {day: k + 1 for k, day in enumerate(rare)}
    folds = [(numbers.get(d, 0), np.flatnonzero(dev.day != d), np.flatnonzero(dev.day == d))
             for d in sorted(dev.day.unique())]
    evaluate("individual", 0, folds, SEEDS)

    for trial in range(1, 6):
        split = StratifiedGroupKFold(4, shuffle=True, random_state=trial)
        pairs = split.split(dev, dev.y, dev.series)
        folds = [(k, tr, va) for k, (tr, va) in zip(sorted(dev.fold.unique()), pairs)]
        evaluate("regroup", trial, folds, SEEDS)
    pd.concat(rows).to_csv(RESULTS / "stability.csv", index=False)


def run_diagnostics():
    torch.set_num_threads(6)
    dev, x = development()
    views = four_views(x)
    fc_comparison(dev, views)
    more_splits(dev, views)


if __name__ == "__main__":
    run_diagnostics()
