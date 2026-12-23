"""Повторные запуски на 560 снимках. Тест в эти расчёты не входит."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F

from src.data import ROOT, TEST_FOLD, load_data, prepare
from src.models import build_model, train_mode
from src.train import RESULTS, EPOCHS, optimizer_for, sample_epochs, tensor

SEEDS = (42, 142, 242)
MIN_DELTA = 0.0001


def development(filtered=True):
    df, images = load_data()
    dev = df[df.fold != TEST_FOLD].copy()
    assert len(dev) == 560 and dev.file.is_unique
    assert set(dev.series).isdisjoint(df.loc[df.fold == TEST_FOLD, "series"])
    x = tensor([prepare(images[i], filtered) for i in dev.index])
    dev["day"] = dev.series.str.split("_").str[2].astype(int)
    return dev.reset_index(drop=True), x


def outer_splits(dev, scheme):
    # Дни без редких классов объединяю. В каждом проходе обучаюсь на всех других группах.
    if scheme == "series":
        labels = dev.fold.to_numpy()
    elif scheme == "date":
        days = dev.loc[dev.y != 1, "day"].unique()
        labels = np.where(dev.day.isin(days), dev.day, 0)
    elif scheme == "matched":
        # Сохранила распределение 69 серий в алфавитном порядке.
        # Подобрала его по числу кадров каждого класса без участия модели.
        allocation = [4, 2, 5, 2, 0, 1, 4, 4, 0, 3, 4, 2, 3, 4, 1, 1, 2, 0, 2, 1, 2, 0, 3,
                      3, 3, 0, 0, 0, 0, 2, 5, 3, 3, 4, 2, 3, 2, 2, 2, 5, 0, 3, 1, 0, 0, 3,
                      0, 0, 0, 0, 3, 0, 5, 3, 2, 1, 3, 2, 4, 0, 3, 5, 3, 3, 3, 3, 5, 0, 2]
        labels = dev.series.map(dict(zip(sorted(dev.series.unique()), allocation))).to_numpy()
        target = [np.bincount(dev.y[b], minlength=3) for _, _, b in outer_splits(dev, "date")]
        assert np.array_equal(pd.crosstab(labels, dev.y).values, target)
    else:
        raise ValueError(scheme)
    for i, group in enumerate(np.unique(labels)):
        k = int(group) if scheme == "series" else i
        tr = np.flatnonzero(labels != group)
        va = np.flatnonzero(labels == group)
        assert set(dev.series[tr]).isdisjoint(dev.series[va])
        if scheme == "date":
            assert set(dev.day[tr]).isdisjoint(dev.day[va])
        yield k, tr, va


def inner_split(dev, tr, split_seed=42):
    # Из 256 вариантов беру ближайший к 20% каждого класса. Ответов модели здесь нет.
    groups = dev.series.to_numpy()[tr]
    labels = dev.y.to_numpy()[tr]
    total = np.bincount(labels, minlength=3)
    split = GroupShuffleSplit(n_splits=256, test_size=0.2, random_state=split_seed)
    best = np.inf
    for a, b in split.split(tr, groups=groups):
        n = np.bincount(labels[b], minlength=3)
        if np.any((n == 0) | (n == total)):
            continue
        error = np.sum((n / total - 0.2) ** 2)
        if error < best:
            best, pair = error, (tr[a], tr[b])
    if not np.isfinite(best):
        raise ValueError("Не нашла разбиение со всеми классами в обеих частях.")
    fit_ids, stop_ids = pair
    assert set(fit_ids) | set(stop_ids) == set(tr)
    assert set(dev.series[fit_ids]).isdisjoint(dev.series[stop_ids])
    return pair


@torch.no_grad()
def frozen_stem(x):
    model = build_model("partial").to(memory_format=torch.channels_last)
    stem = nn.Sequential(*list(model.children())[:-3]).eval()
    assert not any(p.requires_grad for p in stem.parameters())
    return torch.cat([stem(b) for b in x.split(16)]).contiguous(memory_format=torch.channels_last)


def coverage_plan(y, tr, seed, chosen):
    # Нахожу первый полный проход в том порядке, в котором подаю кадры.
    batches = sample_epochs(tr, y.numpy(), seed)
    counts, seen = [], set()
    for ids in batches:
        seen.update(ids)
        assert seen.issubset(set(tr))
        counts.append(len(seen))
    minimum = counts.index(len(tr)) + 1
    used = max(chosen, minimum)
    return dict(total=len(tr), seen=counts[chosen - 1], minimum=minimum,
                used=used, seen_after=counts[used - 1])


def partial_fit(h, y, tr, seed, epochs, stop_ids=None, monitor=None, full_pass=False):
    torch.manual_seed(seed)
    model = build_model("partial").to(memory_format=torch.channels_last)
    opt = optimizer_for(model, "partial")

    def forward(z):
        return model.fc(model.avgpool(model.layer4(z)).flatten(1))

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        logits = torch.cat([forward(b) for b in h[ids].split(32)])
        return logits.argmax(1).numpy(), F.cross_entropy(logits, y[ids], reduction="none").numpy()

    best, chosen = np.inf, epochs
    trace = []
    batches = sample_epochs(tr, y.numpy(), seed)
    seen = set()
    for e, ids in enumerate(batches[:epochs], 1):
        seen.update(ids)
        train_mode(model, "partial")
        for idx in np.split(ids, 12):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(h[idx]), y[idx])
            loss.backward()
            opt.step()

        if stop_ids is not None:
            _, ce = evaluate(stop_ids)
            trace.append(dict(epoch=e, stop_ce=ce.mean(), inner_seen=len(seen), inner_total=len(tr)))
            if ce.mean() < best - MIN_DELTA:
                best, chosen = ce.mean(), e
            if e - chosen >= 2 and len(seen) == len(tr):
                break
        if monitor is not None:
            # Отдельный проход для графика восьми эпох. На обучение он не влияет.
            pred, ce = evaluate(np.arange(len(y)))
            row = dict(epoch=e)
            for name, part in [("train", tr), ("val", monitor)]:
                row[name + "_ce"] = ce[part].mean()
                row[name + "_f1"] = f1_score(y[part], pred[part], average="macro")
                row[name + "_errors"] = (pred[part] != y.numpy()[part]).sum()
            trace.append(row)
    assert seen.issubset(set(tr))
    if full_pass:
        assert seen == set(tr)
    return chosen, trace, evaluate


def answers(dev, va, pred, loss, params):
    return pd.DataFrame(dict(file=dev.file[va].values, true=dev.y[va].values,
                             pred=pred, loss=loss, **params))


def partial_early(dev, h, schemes=("series", "date")):
    y = torch.tensor(dev.y.values)
    rows, curves, corrected, coverage = [], [], [], []
    for scheme in schemes:
        for k, tr, va in outer_splits(dev, scheme):
            a, b = inner_split(dev, tr)
            for seed in SEEDS:
                s = seed + k
                ep, trace, _ = partial_fit(h, y, a, s, EPOCHS, stop_ids=b, full_pass=True)
                params = dict(strategy=scheme, seed=seed, fold=k, chosen=ep)
                curves.extend(dict(**params, **r) for r in trace)
                plan = coverage_plan(y, tr, s, ep)
                coverage.append(dict(**params, **plan))
                # Сохраняю оба результата. Длины обучения определены до проверки.
                _, _, evaluate = partial_fit(h, y, tr, s, ep, full_pass=plan["used"] == ep)
                before = answers(dev, va, *evaluate(va), params)
                rows.append(before)
                if plan["used"] > ep:
                    _, _, evaluate = partial_fit(h, y, tr, s, plan["used"], full_pass=True)
                    after = answers(dev, va, *evaluate(va), params)
                else:
                    after = before
                corrected.append(after.assign(used=plan["used"]))
                print(scheme, k, seed, "сигнал", ep, "с полным охватом", plan["used"], flush=True)
    pd.concat(rows).to_csv(RESULTS / "early_answers.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "early_history.csv", index=False)
    pd.concat(corrected).to_csv(RESULTS / "covered_answers.csv", index=False)
    pd.DataFrame(coverage).to_csv(RESULTS / "coverage.csv", index=False)


def partial_fixed(dev, h):
    y = torch.tensor(dev.y.values)
    rows, curves = [], []
    for scheme in ("series", "date", "matched"):
        for k, tr, va in outer_splits(dev, scheme):
            for seed in ((42,) if scheme == "matched" else SEEDS):
                monitor = va if scheme == "series" else None
                _, trace, evaluate = partial_fit(h, y, tr, seed + k, EPOCHS, monitor=monitor, full_pass=True)
                params = dict(strategy=scheme, seed=seed, fold=k)
                curves.extend(dict(**params, **r) for r in trace)
                rows.append(answers(dev, va, *evaluate(va), params))
                print(scheme, k, seed, "восемь эпох", flush=True)
    pd.concat(rows).to_csv(RESULTS / "repeat_answers.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "repeat_history.csv", index=False)


HEAD_STEPS = 150


@torch.no_grad()
def four_views(x):
    # Усредняю признаки уже после свёрток. У каждого снимка четыре положения.
    model = build_model("head").to(memory_format=torch.channels_last).eval()
    model.fc = nn.Identity()
    assert not any(p.requires_grad for p in model.parameters())
    features = []
    for k in range(4):
        rotated = torch.rot90(x, k, (-2, -1))
        features.append(torch.cat([model(b) for b in rotated.split(16)]))
    return torch.stack(features)


def train_fc(z, y, tr, seed, stop_ids=None, keep=(), lr=0.003, decay=0.01):
    torch.manual_seed(seed)
    fc = nn.Linear(z.shape[1], 3)
    optimizer = torch.optim.AdamW(fc.parameters(), lr=lr, weight_decay=decay)
    x_fit, y_fit = z[tr], y[tr]
    weight = 1 / torch.bincount(y_fit).float()
    best, chosen = np.inf, HEAD_STEPS
    trace, states = [], {}
    for step in range(1, HEAD_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fc(x_fit), y_fit, weight=weight)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if step in keep:
                states[step] = (fc.weight.clone(), fc.bias.clone())
            if stop_ids is None:
                if step == max(keep):
                    break
                continue
            # Для сравнения беру обычные потери без весов, по одному разу на кадр.
            train_ce = F.cross_entropy(fc(x_fit), y_fit).item()
            stop_ce = F.cross_entropy(fc(z[stop_ids]), y[stop_ids]).item()
            trace.append(dict(step=step, train_ce=train_ce, stop_ce=stop_ce))
            if stop_ce < best - MIN_DELTA:
                best, chosen = stop_ce, step
            if step - chosen >= 10:
                break
    return chosen, trace, states


def average_fc(states):
    # У линейных слоёв это равносильно усреднению их ответов до softmax.
    return tuple(torch.stack(v).mean(0) for v in zip(*states))


def fc_answers(dev, z, y, tr, va, state, params):
    pred = F.linear(z[va], *state)
    ce = F.cross_entropy(pred, y[va], reduction="none")
    train = F.linear(z[tr], *state)
    params = dict(**params, train_ce=F.cross_entropy(train, y[tr]).item(),
                  train_errors=(train.argmax(1) != y[tr]).sum().item())
    return answers(dev, va, pred.argmax(1).numpy(), ce.numpy(), params)


def compare_heads(dev, features):
    y = torch.tensor(dev.y.values)
    rows, curves = [], []
    for strategy in ("series", "date"):
        for k, tr, va in outer_splits(dev, strategy):
            a, b = inner_split(dev, tr)
            for views, z in [(1, features[0]), (4, features.mean(0))]:
                params = dict(strategy=strategy, fold=k, views=views)
                ensemble = []
                for seed in SEEDS:
                    s = seed + k
                    ep, trace, _ = train_fc(z, y, a, s, stop_ids=b)
                    curves.extend(dict(**params, seed=seed, chosen=ep, **r) for r in trace)
                    _, _, states = train_fc(z, y, tr, s, keep=(ep, HEAD_STEPS))
                    for rule, n in [("early", ep), ("fixed", HEAD_STEPS)]:
                        p = dict(**params, seed=seed, rule=rule, chosen=n)
                        rows.append(fc_answers(dev, z, y, tr, va, states[n], p))
                    ensemble.append(states[ep])
                if views == 4:
                    p = dict(**params, seed=-1, rule="mean", chosen=np.nan)
                    rows.append(fc_answers(dev, z, y, tr, va, average_fc(ensemble), p))
    pd.concat(rows).to_csv(RESULTS / "fc_answers.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "fc_history.csv", index=False)


def save_head(dev, features):
    # Для итоговых весов длину обучения выбираю заново внутри 560 снимков.
    z = features.mean(0)
    y = torch.tensor(dev.y.values)
    tr = np.arange(len(dev))
    a, b = inner_split(dev, tr)
    states, curves = [], []
    for seed in SEEDS:
        ep, trace, _ = train_fc(z, y, a, seed, stop_ids=b)
        curves.extend(dict(seed=seed, chosen=ep, **r) for r in trace)
        _, _, weights = train_fc(z, y, tr, seed, keep=(ep,))
        states.append(weights[ep])
    weight, bias = average_fc(states)
    model = build_model("head").eval()
    model.fc.load_state_dict({"weight": weight, "bias": bias})
    pd.DataFrame(curves).to_csv(RESULTS / "final_history.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "views": 4, "experiment": "head"},
               ROOT / "plankton.pt")


def filter_control():
    dev, x = development(filtered=False)
    h = frozen_stem(x)
    y = torch.tensor(dev.y.values)
    rows = []
    for k, tr, va in outer_splits(dev, "series"):
        _, _, evaluate = partial_fit(h, y, tr, 42 + k, EPOCHS, full_pass=True)
        rows.append(answers(dev, va, *evaluate(va), dict(fold=k, seed=42)))
        print("Без фильтра и аугментаций", k, flush=True)
    pd.concat(rows).to_csv(RESULTS / "plain_answers.csv", index=False)


def stress_head(dev, features):
    # Меняю либо освещение на проверке, либо серии для выбора числа шагов.
    df, images = load_data()
    assert df.loc[df.fold != TEST_FOLD, "file"].tolist() == dev.file.tolist()
    raw = np.stack([prepare(images[i]) for i in df.index[df.fold != TEST_FOLD]])
    z = features.mean(0)
    shifted = {0: z}
    for delta in (-8, 8):
        changed = np.clip(raw.astype("float32") + delta, 0, 255)
        shifted[delta] = four_views(tensor(changed)).mean(0)

    torch.set_num_threads(1)
    y = torch.tensor(dev.y.values)
    rows = []
    for scheme in ("series", "date"):
        for k, tr, va in outer_splits(dev, scheme):
            for split_seed in SEEDS:
                a, b = inner_split(dev, tr, split_seed)
                states = []
                for seed in SEEDS:
                    s = seed + k
                    ep, _, _ = train_fc(z, y, a, s, stop_ids=b)
                    _, _, weights = train_fc(z, y, tr, s, keep=(ep,))
                    states.append(weights[ep])
                for delta in ((-8, 0, 8) if split_seed == 42 else (0,)):
                    params = dict(strategy=scheme, fold=k, split_seed=split_seed, shift=delta)
                    pred = F.linear(shifted[delta][va], *average_fc(states))
                    ce = F.cross_entropy(pred, y[va], reduction="none")
                    rows.append(answers(dev, va, pred.argmax(1).numpy(), ce.numpy(), params))
    pd.concat(rows).to_csv(RESULTS / "stress_answers.csv", index=False)


def run_checks():
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    dev, x = development()
    h = frozen_stem(x)
    partial_fixed(dev, h)
    partial_early(dev, h)
    filter_control()
    features = four_views(x)
    torch.set_num_threads(1)
    compare_heads(dev, features)
    save_head(dev, features)
    torch.set_num_threads(6)
    stress_head(dev, features)


if __name__ == "__main__":
    run_checks()
