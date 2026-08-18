# DRIFT-SENSE

## Setup

1. Clone the repository:

```bash
git clone https://github.com/baigan23/Semicon
cd Semicon
```

2. Install the required Python packages:

```bash
pip install -r requirements.txt
```

3. Make sure the trained model weights and training script are available in the repository.

---

## Option 1 — Generate Sample Data

Run:

```bash
python drift_sense_inference.py
```

Choose:

```text
1
```

Enter the number of image pairs you want to generate **per difficulty level**.

For example, entering `1` generates:

- 1 Easy pair
- 1 Medium pair
- 1 High pair

The generated images will be saved automatically, and the output location will be displayed in the terminal.

---

## Option 2 — Generate Data and Run Localization

Run:

```bash
python drift_sense_inference.py
```

Choose:

```text
2
```

Enter the number of image pairs you want to generate per difficulty level.

The generated image pairs are then passed through the localization model. The predicted reference center is compared with the ground-truth center.

---

## Option 3 — Run Localization on Your Own Images

Run:

```bash
python drift_sense_inference.py
```

Choose:

```text
3
```

Then provide:

1. The path to the **reference image**
2. The path to the **search image**

The script will output the predicted reference center `(x, y)` in the search image.

---

## Direct Inference

For evaluation on a reference/search image pair, the script can also be run directly:

```bash
python drift_sense_inference.py <REFERENCE_IMAGE_PATH> <SEARCH_IMAGE_PATH>
```

For example:

```bash
python drift_sense_inference.py reference.png search.png
```

The script automatically loads the trained model and outputs the predicted center:

```text
(x, y)
```

No source-code modifications are required.
