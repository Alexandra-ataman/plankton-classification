"""Обучение, сравнение на четырёх фолдах и проверка выбранной модели."""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn

from src.data import CLASSES, ROOT, TEST_FOLD, augment, load_data, prepare
from src.models import build_model, train_mode

SEED = 42
EPOCHS = 8
RESULTS = ROOT / "results"
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


@dataclass(frozen=True)
class Experiment:
    mode: str
    batch: int = 16
    aug: bool = True
    filtered: bool = True


EXPERIMENTS = {
    "cnn": Experiment("cnn"),
    "head": Experiment("head"),
    "partial": Experiment("partial"),
    "full": Experiment("full"),
    "batch8": Experiment("partial", batch=8),
    "batch32": Experiment("partial", batch=32),
    "no_aug": Experiment("partial", aug=False),
    "no_filter": Experiment("partial", filtered=False),
}


def sample_epochs(train, y, seed):
    # Чередую случайные перестановки. Каждый кадр встречается до начала нового круга.
    rng = np.random.default_rng(seed)
    streams = []
    for label, per_epoch in enumerate([32, 128, 32]):
        ids = train[y[train] == label]
        n = EPOCHS * per_epoch
        rounds = [rng.permutation(ids) for _ in range((n + len(ids) - 1) // len(ids))]
        streams.append(np.concatenate(rounds)[:n].reshape(EPOCHS, per_epoch))
    return [rng.permutation(row) for row in np.hstack(streams)]


def tensor(images):
    # У серого изображения три одинаковых канала до нормализации.
    x = torch.from_numpy(np.stack(images)).float()[..., None] / 255
    return ((x - MEAN) / STD).permute(0, 3, 1, 2)


def optimizer_for(model, mode):
    if mode == "cnn":
        groups = model.parameters()
    else:
        body = [p for name, p in model.named_parameters()
                if p.requires_grad and not name.startswith("fc.")]
        groups = [{"params": model.fc.parameters()}]
        if body:
            groups.append({"params": body, "lr": 0.0001})
    return torch.optim.AdamW(groups, lr=0.001, weight_decay=0.0001)


@torch.no_grad()
def predict(model, x):
    model.eval()
    logits = torch.cat([model(batch) for batch in x.split(32)])
    return logits.softmax(dim=1).cpu().numpy()


def scores(y, pred):
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }


def fit(cfg, images, y, train, valid, seed, final=False, observe=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)
    model = build_model(cfg.mode).to(memory_format=torch.channels_last)
    optimizer = optimizer_for(model, cfg.mode)
    criterion = nn.CrossEntropyLoss()
    prob = None
    if len(valid):
        x_val = tensor(images[valid])
    labels = torch.as_tensor(y, dtype=torch.long)
    history = []

    for epoch, indices in enumerate(sample_epochs(train, y, seed), 1):
        train_mode(model, cfg.mode)
        samples = images[indices]
        if cfg.aug:
            samples = [augment(img, rng) for img in samples]
        x = tensor(samples)
        losses = []
        for batch, target in zip(x.split(cfg.batch), labels[indices].split(cfg.batch)):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        row = {"epoch": epoch, "train_loss": np.mean(losses)}
        if len(valid) and (not final or epoch == EPOCHS):
            prob = predict(model, x_val)
            # В некоторых днях есть только один класс. Для них считаю метрики после объединения.
            if len(np.unique(y[valid])) == len(CLASSES):
                row.update(scores(y[valid], prob.argmax(axis=1)))
        if observe is not None:
            observe(epoch, model)
        history.append(row)
    return model, history, prob


def predictions(df, ids, prob):
    table = df.loc[ids, ["file", "series", "fold", "class"]].copy()
    table["pred"] = np.array(CLASSES)[prob.argmax(axis=1)]
    for i, name in enumerate(CLASSES):
        table["p_" + name] = prob[:, i]
    return table


def cross_validate(df, images):
    RESULTS.mkdir(exist_ok=True)
    y, folds = df.y.to_numpy(), df.fold.to_numpy()
    df.to_csv(RESULTS / "split.csv", index=False)
    prepared = {flag: np.stack([prepare(im, flag) for im in images])
                for flag in [True, False]}
    history, outputs = [], []
    for name, cfg in EXPERIMENTS.items():
        for k in sorted(set(folds) - {TEST_FOLD}):
            train = np.flatnonzero((folds != k) & (folds != TEST_FOLD))
            valid = np.flatnonzero(folds == k)
            assert not set(df.series[train]) & set(df.series[valid])
            model, rows, prob = fit(cfg, prepared[cfg.filtered], y, train, valid, SEED + k)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            history.extend(dict(experiment=name, fold=k, **asdict(cfg),
                                trainable=n_params, **row) for row in rows)
            outputs.append(predictions(df, valid, prob).assign(experiment=name))
            print(f"{name}, фолд {k}, macro-F1 = {rows[-1]['macro_f1']:.4f}", flush=True)
            pd.DataFrame(history).to_csv(RESULTS / "history.csv", index=False)
            pd.concat(outputs).to_csv(RESULTS / "validation.csv", index=False)
    return summarize(pd.DataFrame(history))


def summarize(history):
    last = history[history.epoch == EPOCHS]
    table = last.groupby("experiment", sort=False).agg(
        mode=("mode", "first"), batch=("batch", "first"), aug=("aug", "first"),
        filtered=("filtered", "first"), trainable=("trainable", "first"),
        macro_f1=("macro_f1", "mean"), std_f1=("macro_f1", "std"),
        balanced_accuracy=("balanced_accuracy", "mean"), accuracy=("accuracy", "mean"),
    )
    return table.sort_values("macro_f1", ascending=False, kind="stable")


def final_test(df, images):
    # Воспроизвожу только исходный опыт. Новые модели на тесте не сравниваю.
    winner = "no_aug"
    cfg = EXPERIMENTS[winner]
    prepared = np.stack([prepare(im, cfg.filtered) for im in images])
    train = np.flatnonzero(df.fold != TEST_FOLD)
    test = np.flatnonzero(df.fold == TEST_FOLD)
    assert not set(df.series[train]) & set(df.series[test])
    model, _, prob = fit(cfg, prepared, df.y.to_numpy(), train, test, SEED, final=True)
    table = predictions(df, test, prob).assign(experiment=winner)
    table.to_csv(RESULTS / "test.csv", index=False)
    torch.save({"experiment": winner, "state_dict": model.state_dict()}, ROOT / "initial.pt")
    return table


def run():
    torch.set_num_threads(6)
    df, images = load_data()
    table = cross_validate(df, images)
    table.to_csv(RESULTS / "experiments.csv")
    print(table.round(4).to_string())
    if not (RESULTS / "test.csv").exists():
        test = final_test(df, images)
        print("Исходный тест", scores(test["class"], test.pred))


if __name__ == "__main__":
    run()
