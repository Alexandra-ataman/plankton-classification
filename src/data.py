"""Данные из задания по компьютерному зрению."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
URL = "https://lms-cdn.skillfactory.ru/assets/courseware/v1/da0b80ff20cb3298e575ab54b801c20e/asset-v1:skillfactory+MIFIML-3sem+2026+type@asset+block/data.zip"
CHECKSUM = "c4206efff4db3c96e768293bac2db8190e398145658e4e0b8ed9b763cbe6a593"
CLASSES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
TEST_FOLD = 2
SIZE = 112


def load_data(path=ROOT / "data.zip"):
    path = Path(path)
    if not path.exists():
        urlretrieve(URL, path)
    if sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Архив отличается от исходного data.zip. Проверьте файл.")

    rows, images = [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".png"):
                continue
            with Image.open(BytesIO(archive.read(name))) as image:
                gray = np.array(image.convert("L"))
                label = Path(name).parent.name
                series = Path(name).stem.rsplit("_", 1)[0]
                rows.append([name, label, CLASSES.index(label), series, image.mode,
                             image.width, image.height, sha256(gray.tobytes()).hexdigest()])
                images.append(gray)
    df = pd.DataFrame(rows, columns=["file", "class", "y", "series", "mode",
                                     "width", "height", "hash"])
    assert df["hash"].is_unique and df["file"].is_unique
    df["fold"] = group_folds(df)
    return df, images


def group_folds(df):
    # Сначала раскладываю серии с редкими классами, затем выравниваю число Mesodinium.
    sizes = pd.crosstab(df.series, df.y).to_dict("index")
    counts = np.zeros((5, 3), dtype=int)
    assignment = {}
    order = sorted(sizes, key=lambda g: (-(sizes[g][0] + sizes[g][2]), -sizes[g][1], g))
    for group in order:
        a, b, c = (sizes[group][k] for k in range(3))
        fold = min(range(5), key=lambda j: (a * counts[j, 0] + c * counts[j, 2],
                                            counts[j, 1], counts[j].sum()))
        assignment[group] = fold
        counts[fold] += [a, b, c]
    assert (counts > 0).all()
    return df.series.map(assignment)


def prepare(image, filtered=True):
    # Цвет полей беру у края кадра. Масштаб одинаковый по обеим осям.
    if filtered:
        image = cv2.bilateralFilter(image, d=5, sigmaColor=12, sigmaSpace=2)
    h, w = image.shape
    scale = SIZE / max(h, w)
    height, width = round(scale * h), round(scale * w)
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    border = np.r_[image[0], image[-1], image[:, 0], image[:, -1]]
    out = np.full((SIZE, SIZE), np.median(border), dtype=np.uint8)
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    out[top:top + height, left:left + width] = resized
    return out


def augment(image, rng):
    # Поворот кратен 90 градусам, поэтому не нужна интерполяция.
    image = np.rot90(image, int(rng.integers(4)))
    shift = rng.uniform(-8, 8)
    return np.clip(image.astype("float32") + shift, 0, 255)
