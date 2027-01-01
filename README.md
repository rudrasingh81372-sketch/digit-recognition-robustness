# Handwritten Digit Recognition under Rotation

A small experiment on a real weakness of image classifiers: a handwritten digit that is easy to recognize upright can become hard to classify after a small rotation.

The question is whether **training with tilted images** can make a simple model more robust, without losing much accuracy on the original images.

![Accuracy vs. rotation](results/accuracy.png)

## Results

Tested on the same 450 held-out images, with a fixed seed of 42:

| Rotation | Baseline | Rotation-augmented |
| ---: | ---: | ---: |
| -30° | 24.44% | 56.22% |
| -20° | 53.78% | 78.00% |
| -15° | 52.67% | 93.11% |
| -10° | 69.56% | 94.44% |
| 0° | 96.22% | 95.78% |
| +10° | 69.11% | 93.11% |
| +15° | 50.67% | 92.67% |
| +20° | 54.44% | 80.44% |
| +30° | 30.44% | 60.44% |

At +15°, augmentation gained 42 percentage points. Upright accuracy fell by only 0.44 percentage points. At ±30° the models still struggle.

One interesting mistake: a tilted 5 was classified as a 4 by the baseline. The augmented model correctly recognized the 5.

![A repaired prediction](results/repaired.png)

## Try the demo

Open `results/demo.html` in a browser. Change the digit and angle to compare the two models' actual predictions on selected held-out examples. It is an offline, precomputed experiment viewer rather than a drawing-based classifier.

## Run the experiment

Python 3.12 was used for the recorded run. The dataset is bundled with scikit-learn; the first run requires no separate dataset download.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The program prints test accuracy and produces the CSV (including per-digit recall), plots, and browser demo in `results/`.

## Method

1. Use scikit-learn's [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html): 1,797 grayscale 8×8 handwritten images.
2. Split once, with stratification, into 1,347 training and 450 test images. Scale pixels to [0,1].
3. Train logistic regression on the 64 upright pixels.
4. Train the same classifier again on the training images plus two rotated variants of each image (-15° and +15°). No test examples enter training.
5. Compare predictions across nine test angles using the same held-out examples.

See [confusion matrices](results/confusion.png) and [full scores](results/accuracy.csv) for more detail.

## Limitations

The rotations are applied to tiny 8×8 images, so interpolation and border clipping affect pixel information. This is one split, not a claim about all handwritten digits or production-grade OCR. The augmented model sees the same training angles as some test conditions; the held-out images are different. Larger rotations remain a challenge.

A useful next experiment would compare rotation around padded images or a small convolutional neural network, using the same test protocol.
