"""Does rotation augmentation make handwritten digit recognition more robust?"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import rotate
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split

SEED = 42
TRAIN_ANGLES = (-15, 15)
TEST_ANGLES = (-30, -20, -15, -10, 0, 10, 15, 20, 30)
ROOT = Path(__file__).resolve().parent


def tilt(images, angle):
    """Rotate each image, never across the sample axis."""
    if angle == 0:
        return images.copy()
    return rotate(images, angle, axes=(1, 2), reshape=False, order=1,
                  mode="constant", cval=0)


def split_data():
    digits = load_digits()
    return train_test_split(digits.images.astype(float) / 16, digits.target,
                            test_size=.25, random_state=SEED, stratify=digits.target)


def features(images):
    return images.reshape(len(images), -1)


def fit_models(x_train, y_train):
    baseline = LogisticRegression(max_iter=1000).fit(features(x_train), y_train)
    # Augment only after splitting, so variants of test images never enter training.
    x_aug = np.concatenate([x_train] + [tilt(x_train, a) for a in TRAIN_ANGLES])
    y_aug = np.tile(y_train, 1 + len(TRAIN_ANGLES))
    augmented = LogisticRegression(max_iter=1000).fit(features(x_aug), y_aug)
    return baseline, augmented


def evaluate(models, x_test, y_test):
    rows, predictions = [], {}
    for angle in TEST_ANGLES:
        images = tilt(x_test, angle)
        predictions[angle] = [model.predict(features(images)) for model in models]
        for name, pred in zip(("baseline", "augmented"), predictions[angle]):
            rows.append({"angle": angle, "model": name,
                         "accuracy": float(accuracy_score(y_test, pred)),
                         "recall": recall_score(y_test, pred, labels=range(10),
                                                average=None).tolist()})
    return rows, predictions


def plot_results(rows, predictions, y_test, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    for name, color in [("baseline", "#b66b40"), ("augmented", "#197b84")]:
        subset = [r for r in rows if r["model"] == name]
        ax.plot([r["angle"] for r in subset], [100 * r["accuracy"] for r in subset],
                marker="o", label=name.title(), color=color, linewidth=2)
    ax.set(xlabel="Test rotation (degrees)", ylabel="Accuracy (%)",
           title="What happens when the digits tilt?", ylim=(0, 101),
           xticks=TEST_ANGLES)
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(out / "accuracy.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    for row, name in enumerate(("Baseline", "Augmented")):
        for col, angle in enumerate((-15, 0, 15)):
            cm = confusion_matrix(y_test, predictions[angle][row], labels=range(10))
            ax = axes[row][col]
            im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=46)
            ax.set(title=f"{name} / {angle:+}°", xlabel="Predicted",
                   ylabel="Actual", xticks=range(10), yticks=range(10))
    fig.colorbar(im, ax=axes, shrink=.8)
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)


def write_demo(x_test, y_test, predictions, out):
    # Fixed examples: first held-out sample of each digit plus one repaired error.
    angles = list(TEST_ANGLES)
    examples = [int(np.flatnonzero(y_test == digit)[0]) for digit in range(10)]
    base, aug = predictions[-15]
    repaired = np.flatnonzero((base != y_test) & (aug == y_test))
    if len(repaired) and int(repaired[0]) not in examples:
        examples.append(int(repaired[0]))
    samples = []
    for i in examples:
        cases = []
        for a in angles:
            b, t = predictions[a]
            cases.append({"angle": a, "pixels": np.round(tilt(x_test[i:i+1], a)[0] * 255).astype(int).ravel().tolist(),
                          "baseline": int(b[i]), "augmented": int(t[i])})
        samples.append({"index": i, "label": int(y_test[i]), "cases": cases})
    template = (ROOT / "demo_template.html").read_text(encoding="utf-8")
    (out / "demo.html").write_text(template.replace("__EXPERIMENT_DATA__",
                                                   json.dumps(samples)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = split_data()
    models = fit_models(x_train, y_train)
    rows, predictions = evaluate(models, x_test, y_test)
    with (out / "accuracy.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["angle", "model", "accuracy", *[f"recall_{n}" for n in range(10)]])
        for r in rows:
            writer.writerow([r["angle"], r["model"], f'{r["accuracy"]:.6f}',
                             *[f"{v:.6f}" for v in r["recall"]]])
    print(f"Train: {len(y_train)} original / {3*len(y_train)} augmented. Test: {len(y_test)}")
    print("Angle   Baseline   Augmented")
    for a in TEST_ANGLES:
        pair = [r["accuracy"] for r in rows if r["angle"] == a]
        print(f"{a:>+4}°    {pair[0]:>8.2%}   {pair[1]:>8.2%}")
    plot_results(rows, predictions, y_test, out)
    write_demo(x_test, y_test, predictions, out)
    base, aug = predictions[-15]
    repaired = np.flatnonzero((base != y_test) & (aug == y_test))
    if len(repaired):
        i = int(repaired[0])
        print(f"Repaired example: test index {i}, actual {y_test[i]}, baseline {base[i]}, augmented {aug[i]} at -15°")
        fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.3), layout="constrained")
        for ax, image, title in zip(axes, [x_test[i], tilt(x_test[i:i+1], -15)[0]],
                                   ["Original", f"-15° | baseline {base[i]}, augmented {aug[i]}"]):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        fig.suptitle(f"Actual digit: {y_test[i]}")
        fig.savefig(out / "repaired.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
