## Summary

```Shell
  Task                          Result
  Eigenfaces for 90% variance   111 of 399 (all 400 images)
  Reconstruction at k=128       Mean RMSE 11.486 of 255 (91.4% of variance)
  Face identification           98.6% mean correct over 10 seeds
  Recognition: known subjects   100% called face (70/70)
  Recognition: new subjects     100% called face (50/50)
  Recognition: non-faces        0/480 called face (including 120 unseen digits)
```

---

## Usage

From the project root, `python -m src.p4` runs everything and writes `out/eigenfaces.png`, `out/reconstruction.png` and `out/variance.png`.

* Requirements: `numpy`, `matplotlib`, and faces at `data/att_faces/s1..s40/1..10.pgm`.
* Optional: MNIST training images at `data/train-images-idx3-ubyte`. If missing: digits test is skipped.

---

## Methodology

### 1. Dimensional Reduction

* **Eigenfaces:** PCA (SVD of the mean-centered 400 x 10,304 image matrix) on all images. Eigenfaces are the rows of `Vt` and PC `k` explains `s_k^2 / sum(s^2)` of the variance.
* **Reconstruction:** Subjects 1, 10, 20, 30 and 40 (first image of ea.) are projected onto the first `k` eigenfaces, then the mean face is added back. RMSE is grey-level (0-255).

### 2. Classification

#### Data Split & Training PCA

* **Train (280):** 8 random images from 35 random subjects (`TRAIN_SUBJ` = 35/40 of subjects and `TRAIN_IMG` = 8/10 of images).
* **Known-subject test (70):** The other 2 images of the 35 subjects.
* **New-subject test (50):** The 10 images of the 5 remaining subjects.
* **PCA:** Refit on the 280 training images only, keeping the fewest PCs that reach 90% of training variance.

#### Task 1: Face Recognition

* **Model:** 4-class LDA (face + 3 non-face kinds) on the 89 PCA coefficients plus the reconstruction RMSE.
* **Non-faces used in training and testing:**
  * Noise: random pixels in [0, 255]
  * Sorted: face's pixels sorted by value
  * Shuffle: face's pixels randomly shuffled
* **Non-face used only in testing:** 120 random 4x-enlarged and 112 x 92 cropped MNIST digits

#### Task 2: Face Identification

* Tested on the 70 known-subject images.

## Results

```Shell
> Eigenfaces for 50/75/90/95/99% variance: 6/30/111/190/325

> Reconstruction (400 images | k eigenfaces | grey level RMSE 0-255):
         Share of PC k %  Cumulative %  Mean RMSE  Worst RMSE
  k=1    17.610           17.610        35.328     53.976
  k=2    12.907           30.516        32.504     43.592
  k=4    5.579            42.936        29.510     39.938
  k=8    2.331            56.187        25.883     34.641
  k=16   0.914            66.863        22.503     30.159
  k=32   0.399            76.156        19.092     27.290
  k=64   0.171            84.400        15.459     20.359
  k=128  0.074            91.444        11.486     14.542
  k=256  0.029            97.408        6.175      8.361
  k=399  0.007            100.000       0.000      0.000

> Split: 280 train | 70 known test | 50 new-subject test | 89 PCs (90% variance)

> Identification: 66/70 correct (94.3%) | misclassified: s19->s15, s28->s37, s32->s18, s33->s30

> Recognition:
                         N    Mean RMSE  Called face %
  Faces: train           280  12.374     100.000
  Faces: known subjects  70   18.018     100.000
  Faces: new subjects    50   21.914     100.000
  Non-face: noise        120  73.717     0.000
  Non-face: sorted       120  14.066     0.000
  Non-face: shuffle      120  48.028     0.000
  Non-face: digits       120  55.187     0.000

> Seeds 42-51 (id % correct/called face):
                              Mean     Std    Min      Max
  Identification (% correct)  98.571   1.782  94.286   100.000
  Faces: train                100.000  0.000  100.000  100.000
  Faces: known subjects       100.000  0.000  100.000  100.000
  Faces: new subjects         100.000  0.000  100.000  100.000
  Non-face: noise             0.000    0.000  0.000    0.000
  Non-face: sorted            0.000    0.000  0.000    0.000
  Non-face: shuffle           0.000    0.000  0.000    0.000
  Non-face: digits            0.000    0.000  0.000    0.000
```

### Eigenfaces

![Mean face and first 15 eigenfaces](out/eigenfaces.png)

### Reconstruction

Each row is one subject. Columns are increasing `k`, then the original.

![Reconstruction at increasing k](out/reconstruction.png)

### Variance

![Cumulative variance vs number of eigenfaces](out/variance.png)

---

## Discussion

### Eigenfaces and importance

- PC 1 (17.6%) is simple lightish-face/dark-hair/dark-eyes.
- PC 2 (12.9%) adds darker eyes, lighter forehead, mouth and refined outline.
- Later PCs capture finer detail (eye detail or glasses) and explain less: 6.8% at PC 3, 1.8% at PC 10, 1.0% at PC 15.
- Importance falls quick then slow: 6 PCs reach 50%, 30 reach 75%, 111 reach 90%, and 325 reach 99%.
- By PC 128, each adds under 0.1%.

### Reconstruction

About 64 eigenfaces recover a somwhat recognizable face and 128 is broadly recognizable with acceptable error.

- `k=1` is a slightly tweaked mean face.
- `k=8-16` (56-67% of variance) is blurry, with RMSE 22-26.
- `k=32-64` (76-84%, RMSE 15-19) is blurry but somewhat recognizable.
- `k=128` is still blurry but significantly more recognizable (RMSE 11.5, about 4.5% of the grey range).
- `k=256` is near the original (RMSE 6.2), missing only fine details.
- `k=399` is basically exact.

### Identification

- **Seed 42:** 66/70 correct (94.3%) with misclassification errors: s19 as s15, s28 as s37, s32 as s18, and s33 as s30
- **Seeds 42-51:** mean 98.6%, standard deviation 1.8, and range 94.3-100

### Recognition

- Reconstruction error grows with unfamiliarity: 12.4 (train) < 18.0 (known) < 21.9 (new subjects).
- Noise (73.7) and shuffle (48.0) have high RMSE since random pixels project poorly onto the eigenfaces.
- Sorted (14.1) has an RMSE between train and known faces, so the coefficients are rejecting.
- Digits (55.2) were never in training and 0/120 are called faces.

### Limitations

- No natural non-face images (objects, scenes, textures) were tested.
- Identification is a closed-set and will always name one of the 35 known subjects.

---
