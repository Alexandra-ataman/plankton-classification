"""Сопоставляю ответы по одному и тому же снимку. Для всех сравнений использую 560 кадров."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.checks import SEEDS
from src.train import RESULTS


def combine_batch8(table, prefix="z"):
    keys = ["file", "day", "true", "fold"]
    cols = [prefix + str(i) for i in range(3)]
    groups = table.groupby(keys, sort=True)
    assert len(table) == 1680 and table.file.nunique() == 560
    assert len(groups) == 560 and groups.seed.nunique().eq(3).all()
    result = groups[cols].mean().reset_index()
    logits = result[cols].to_numpy()
    result["pred"] = logits.argmax(axis=1)
    result["confidence"] = 1 / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
    return result


def compare_days(batch8, frozen, ref, trial, shift):
    # Проверяю метки и соответствие файлов исходным группам дней.
    for t in (batch8, frozen):
        assert len(t) == 560 and t.file.is_unique and set(t.file) == set(ref.index)
        assert np.array_equal(t.true, ref.loc[t.file, "true"])
    assert np.array_equal(batch8.fold, ref.loc[batch8.file, "fold"])
    rows = []
    for model, t in [("Батч 8", batch8), ("Замороженная сеть", frozen)]:
        correct = t[t.true == t.pred].true.value_counts()
        rows.append(dict(trial=trial, shift=shift, model=model,
                         macro_f1=f1_score(t.true, t.pred, average="macro"),
                         correct=int((t.true == t.pred).sum()),
                         Leegaardiella=int(correct.get(0, 0)), amoeba=int(correct.get(2, 0))))
    return rows


def sensitivity():
    main = pd.read_csv(RESULTS / "batch8_days.csv")
    f = pd.read_csv(RESULTS / "fc_answers.csv")
    ref = f[(f.strategy == "date") & (f.rule == "mean")].set_index("file")
    changes = pd.read_csv(RESULTS / "stress_answers.csv")
    stability = pd.read_csv(RESULTS / "stability.csv")
    rows = []
    for trial in range(3):
        src = main if trial == 0 else pd.read_csv(RESULTS / f"batch8_extra_{trial}.csv")
        assert set(src.seed) == {s + 300 * trial for s in SEEDS}
        assert np.array_equal(src[["z0", "z1", "z2"]].to_numpy().argmax(axis=1), src.pred)
        other = stability[(stability.scheme == "date") & (stability.trial == trial)]
        if trial == 0:
            assert np.array_equal(other.pred, ref.loc[other.file, "pred"])
        rows.extend(compare_days(combine_batch8(src), other, ref, trial, 0))
    for delta, prefix in [(-8, "minus"), (8, "plus")]:
        other = changes[(changes.strategy == "date") & (changes.split_seed == 42)
                        & (changes["shift"] == delta)]
        rows.extend(compare_days(combine_batch8(main, prefix), other, ref, 0, delta))
    return pd.DataFrame(rows)


def batch8_curve():
    # Каждый кадр встречается на проверке один раз, в обучении остальных пяти моделей пять раз.
    log = pd.read_csv(RESULTS / "batch8_progress.csv")
    keys = ["epoch", "fold", "file", "true", "validation"]
    assert log.groupby(keys).seed.nunique().eq(3).all()
    assert len(log) == 3 * 6 * 560 * 3 and not log.duplicated(keys + ["seed"]).any()
    logits = ["z0", "z1", "z2"]
    mean = log.groupby(keys)[logits].mean().reset_index()
    z = mean[logits].to_numpy()
    mean["loss"] = np.logaddexp.reduce(z, axis=1) - z[np.arange(len(mean)), mean.true]
    mean["pred"] = z.argmax(axis=1)
    ref = combine_batch8(pd.read_csv(RESULTS / "batch8_days.csv")).set_index("file")
    assert np.array_equal(mean.validation, mean.fold.to_numpy() == ref.loc[mean.file, "fold"].to_numpy())
    rows = []
    for epoch, part in mean.groupby("epoch"):
        train, valid = part[~part.validation], part[part.validation]
        assert len(valid) == 560 and valid.file.is_unique and len(train) == 5 * len(valid)
        if epoch == 8:
            assert np.array_equal(valid.pred, ref.loc[valid.file, "pred"])
        rows.append(dict(epoch=epoch, train_ce=train.loss.mean(), check_ce=valid.loss.mean(),
                         mean_fold_ce=valid.groupby("fold").loss.mean().mean(),
                         errors=int((valid.true != valid.pred).sum()),
                         macro_f1=f1_score(valid.true, valid.pred, average="macro")))
    return pd.DataFrame(rows)
