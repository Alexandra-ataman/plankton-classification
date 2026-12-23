"""Проверка по дням. Для каждого снимка беру ответ модели, которая этот день не видела."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.checks import SEEDS, outer_splits
from src.comparison import combine_batch8
from src.train import RESULTS
from src.data import TEST_FOLD


def compare_leegaardiella():
    split = pd.read_csv(RESULTS / "split.csv")
    dev = split[split.fold != TEST_FOLD].reset_index(drop=True).copy()
    dev["day"] = dev.series.str.split("_").str[2].astype(int)
    dev["group"] = -1
    for k, tr, va in outer_splits(dev, "date"):
        assert not set(dev.day[tr]) & set(dev.day[va])
        dev.loc[va, "group"] = k
    assert len(dev) == 560 and dev.file.is_unique and (dev.group >= 0).all()
    assert dev.loc[dev.y == 0, "day"].value_counts().to_dict() == {280: 4, 361: 4}
    ref = dev.set_index("file")
    heads = pd.read_csv(RESULTS / "single_heads.csv")
    saved = pd.read_csv(RESULTS / "stability.csv")
    saved = saved[saved.scheme == "date"]
    records = []
    for trial in range(3):
        file = "batch8_days.csv" if trial == 0 else f"batch8_extra_{trial}.csv"
        seeds = [s + 300 * trial for s in SEEDS]
        batch = pd.read_csv(RESULTS / file)
        head = heads[heads.seed.isin(seeds)]
        for model, runs in [("batch8", batch), ("frozen", head)]:
            assert set(runs.seed) == set(seeds)
            assert not runs.duplicated(["file", "seed"]).any()
            # Для обеих моделей усредняю три оценки каждого класса до softmax.
            avg = combine_batch8(runs)
            assert set(avg.file) == set(ref.index)
            for key, col in [("day", "day"), ("fold", "group"), ("true", "y")]:
                assert np.array_equal(avg[key], ref.loc[avg.file, col])
            if model == "frozen":
                prev = saved[saved.trial == trial].set_index("file")
                assert np.array_equal(avg.pred, prev.loc[avg.file, "pred"])
            records.append(avg[["file", "day", "fold", "true", "pred"]].assign(
                model=model, trial=trial, seeds=", ".join(map(str, seeds))))

    # У замороженной сети есть ещё три проверки без пары с батчем 8.
    for trial in (3, 4, 5):
        other = saved[saved.trial == trial].copy()
        assert other.file.is_unique and set(other.file) == set(ref.index)
        assert np.array_equal(other.true, ref.loc[other.file, "y"])
        other["day"] = other.file.map(ref.day)
        other["fold"] = other.file.map(ref.group)
        other["seeds"] = ", ".join(str(s + trial * 300) for s in SEEDS)
        records.append(other.drop(columns="scheme").assign(model="frozen"))
    answers = pd.concat(records, ignore_index=True)
    by_day, by_trial = [], []
    for (model, trial, seeds), t in answers.groupby(["model", "trial", "seeds"]):
        keys = dict(model=model, trial=trial, seeds=seeds)
        assert len(t) == 560 and t.file.is_unique
        for day, part in t.groupby("day"):
            rare = part[part.true == 0]
            by_day.append(dict(**keys, day=day, n=len(part), actual=len(rare),
                               tp=sum(rare.pred == 0), missed_as_mesodinium=sum(rare.pred == 1),
                               missed_as_amoeba=sum(rare.pred == 2),
                               fp=sum((part.true != 0) & (part.pred == 0))))
        tp = sum((t.true == 0) & (t.pred == 0))
        fp = sum((t.true != 0) & (t.pred == 0))
        by_trial.append(dict(**keys, tp=tp, fp=fp, fn=8-tp, precision=tp/(tp+fp),
                             recall=tp/8, f1=2*tp/(8+tp+fp),
                             amoeba=sum((t.true == 2) & (t.pred == 2)),
                             macro_f1=f1_score(t.true, t.pred, average="macro")))
    return answers, pd.DataFrame(by_day), pd.DataFrame(by_trial)


def rotation_check():
    runs = pd.read_csv(RESULTS / "batch8_days.csv")
    original = combine_batch8(runs)
    checks = []
    for angle in (0, 90, 180, 270):
        cur = combine_batch8(runs, f"r{angle}_" if angle else "z")
        assert cur.file.equals(original.file)
        checks.append(dict(angle=angle, changed=sum(cur.pred != original.pred),
                           errors=sum(cur.pred != cur.true), tp=sum((cur.true == 0) & (cur.pred == 0)),
                           fp=sum((cur.true != 0) & (cur.pred == 0)),
                           macro_f1=f1_score(cur.true, cur.pred, average="macro")))
    return pd.DataFrame(checks)


if __name__ == "__main__":
    answers, daily, totals = compare_leegaardiella()
    answers.to_csv(RESULTS / "ensemble_answers.csv", index=False)
    daily.to_csv(RESULTS / "leegaardiella_days.csv", index=False)
    totals.to_csv(RESULTS / "leegaardiella_trials.csv", index=False)
    rotation_check().to_csv(RESULTS / "rotations.csv", index=False)
