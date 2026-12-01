import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path


# ----- Config -----

ROOT = Path(__file__).resolve().parents[1]
MNIST = ROOT / "data" / "train-images-idx3-ubyte"
DATA = ROOT / "data" / "att_faces"
OUT  = ROOT / "out"

SEED = 42
SEEDS = 10

H, W = 112, 92

TRAIN_SUBJ = 35 / 40  # Subjects in the training set
TRAIN_IMG  = 8 / 10   # Subject's images in the training set
SHOW = 5              # Subjects to reconstruct
KEEP  = 0.90          # Training variance

NONFACE = {
  "noise":   lambda f, rng: rng.uniform(0, 255, f.size),  # Noise plain and simple
  "sorted":  lambda f, rng: np.sort(f),                   # Sorted face pixels
  "shuffle": lambda f, rng: rng.permutation(f),           # Randomized face pixels
}


# ----- Methods -----

def load():
  """
  Returns (X, subject): an image/row and 0-based subject of each.
  """
  dirs = sorted(DATA.glob("s*"), key=lambda d: int(d.name[1:]))
  files = [f for d in dirs for f in sorted(d.glob("*.pgm"), key=lambda f: int(f.stem))]

  return (
    np.array([np.frombuffer(f.read_bytes()[-H * W:], dtype=np.uint8) for f in files], dtype=float),
    np.repeat(np.arange(len(dirs)), len(files) // len(dirs))
  )


def digits(rng, n):
  """
  Returns n random digits as rows of 112 x 92 grey pixels.
  """
  raw = np.memmap(MNIST, dtype=np.uint8, mode="r", offset=16).reshape(-1, 28, 28)
  big = raw[rng.choice(len(raw), n, replace=False)].repeat(4, axis=1).repeat(4, axis=2)
  return big[:, :, 10:102].reshape(n, -1).astype(float) # Crop to face size


def pca(X):
  """
  Returns (mean face, eigenfaces, cumulative share of variance).
  """
  mu = X.mean(axis=0)
  _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
  return mu, Vt, np.cumsum(s ** 2) / (s ** 2).sum()


def lda(Z, g):
  """
  Returns a function that labels new rows.
  """
  classes, idx = np.unique(g, return_inverse=True)

  M = np.array([Z[idx == c].mean(axis=0) for c in range(len(classes))])
  S = (Z - M[idx]).T @ (Z - M[idx]) / (len(Z) - len(classes))
  A = np.linalg.solve(S, M.T).T
  b = np.log(np.bincount(idx) / len(Z)) - 0.5 * (A * M).sum(axis=1)
  
  return lambda Q: classes[(Q @ A.T + b).argmax(axis=1)]


# ----- Output Helpers -----

def sheet(name, imgs, cols, titles, **kw):
  """
  Saves a grid of images to the output dir.
  """
  rows = len(imgs) // cols
  fig, axes = plt.subplots(rows, cols, figsize=(1.3 * cols, 1.75 * rows), squeeze=False)

  for ax, img, title in zip(axes.flat, imgs, titles):
    ax.imshow(img.reshape(H, W), cmap="gray", **kw)
    ax.set_title(title, fontsize=7)
    ax.axis("off")
    
  fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
  plt.close(fig)


def tabulate(title, cols, labels, rows):
  """
  Table print helper.
  """
  rows = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in rows]
  wth = [max(map(len, col)) for col in zip(cols, *rows)]
  pad = max(map(len, labels))

  print(f"> {title}:")
  for label, row in zip(["", *labels], [cols, *rows]):
    print(f"  {label:<{pad}}  " + "  ".join(f"{v:<{w}}" for v, w in zip(row, wth)).rstrip())
  print()


# ----- Main -----

def reduce(X, subj):
  """
  How fast importance decays and reconstruction from k Eigenfaces.
  """
  levels = (0.50, 0.75, 0.90, 0.95, 0.99)
  rows = []

  mu, P, cum = pca(X)
  sov = np.diff(cum, prepend=0)
  Y = (X - mu) @ P.T

  n = subj.max() + 1
  show = np.unique(np.linspace(0, n - 1, min(SHOW, n)).astype(int)) * (len(X) // n)
  ks = [*(2 ** i for i in range(len(X).bit_length()) if 2 ** i < len(X) - 1), len(X) - 1]
  
  for k in ks:
    rmse = np.sqrt(((X - mu - Y[:, :k] @ P[:k]) ** 2).mean(axis=1))
    rows.append([100 * sov[k - 1], 100 * cum[k - 1], rmse.mean(), rmse.max()])

  print("> Eigenfaces for 50/75/90/95/99% variance: " + "/".join(str(np.searchsorted(cum, v) + 1) for v in levels) + "\n")
  tabulate(f"Reconstruction ({len(X)} images | k eigenfaces | grey level RMSE 0-255)", ["Share of PC k %", "Cumulative %", "Mean RMSE", "Worst RMSE"], [f"k={k}" for k in ks], rows)

  rec = [img for i in show for img in [*(mu + Y[i, :k] @ P[:k] for k in ks), X[i]]]
  
  sheet("eigenfaces.png", [mu, *P[:15]], 8, ["Mean face"] + [f"PC {i + 1}: {sov[i]:.1%}" for i in range(15)])
  sheet("reconstruction.png", rec, len(ks) + 1, [*(f"k={k}" for k in ks), "original"] * len(show), vmin=0, vmax=255)

  plt.figure(figsize=(6, 3.5))
  plt.plot(range(1, len(cum) + 1), 100 * cum)
  plt.xlabel("# Eigenfaces")
  plt.ylabel("Cumulative variance (%)")
  plt.savefig(OUT / "variance.png", dpi=150, bbox_inches="tight")
  plt.close()


def classify(X, subj, rng, show=True):
  """
  Train: TRAIN_SUBJ x TRAIN_IMG.
  Test: Subject's other images, unseen subjects, and non-faces.
  """
  n, per = subj.max() + 1, len(X) // (subj.max() + 1)
  seen = np.isin(subj, rng.permutation(n)[:round(TRAIN_SUBJ * n)])
  pick = rng.random((n, per)).argsort(axis=1).ravel() < round(TRAIN_IMG * per)
  train, known, new = seen & pick, seen & ~pick, ~seen

  mu, P, cum = pca(X[train])
  P = P[:np.searchsorted(cum, KEEP) + 1]

  coef = lambda A: (A - mu) @ P.T
  rmse = lambda A: np.sqrt(((A - mu - coef(A) @ P) ** 2).mean(axis=1))[:, None]
  fake = lambda A: {f"Non-face: {kind}": np.array([make(f, rng) for f in A]) for kind, make in NONFACE.items()}

  if show:
    print(f"> Split: {train.sum()} train | {known.sum()} known test | {new.sum()} new-subject test | {len(P)} PCs ({KEEP:.0%} variance)\n")

  # Identification:
  pred = lda(coef(X[train]), subj[train])(coef(X[known]))
  hits = pred == subj[known]
  misses = ", ".join(f"s{t + 1}->s{p + 1}" for t, p in zip(subj[known][~hits], pred[~hits]))

  if show:
    print(f"> Identification: {hits.sum()}/{hits.size} correct ({hits.mean():.1%}) | misclassified: {misses or 'none'}\n")

  # Recognition:
  feat = lambda A: np.c_[coef(A), rmse(A)]
  neg = np.vstack(list(fake(X[train][::7]).values()))
  kind = -np.repeat(np.arange(len(NONFACE)), len(neg) // len(NONFACE))
  label = lda(np.vstack([feat(X[train]), feat(neg)]), np.r_[np.ones(train.sum()), kind])

  groups = {"Faces: train": X[train], "Faces: known subjects": X[known], "Faces: new subjects": X[new], **fake(X[~train]), **({"Non-face: digits": digits(rng, 120)} if MNIST.exists() else {})}
  rows = [[len(A), rmse(A).mean(), 100 * (label(feat(A)) == 1).mean()] for A in groups.values()]

  if show:
    if not MNIST.exists(): print(f"> MNIST not found at {MNIST}: skipping digits\n")
    tabulate("Recognition", ["N", "Mean RMSE", "Called face %"], list(groups), rows)

  return {"Identification (% correct)": 100 * hits.mean(), **{g: r[2] for g, r in zip(groups, rows)}}


def main():
  OUT.mkdir(exist_ok=True)
  X, subj = load()

  reduce(X, subj)
  runs = [classify(X, subj, np.random.default_rng(SEED + i), show=i == 0) for i in range(SEEDS)]
  res = np.array([list(r.values()) for r in runs])

  tabulate(
    f"Seeds {SEED}-{SEED + SEEDS - 1} (id % correct/called face)", ["Mean", "Std", "Min", "Max"],
    list(runs[0]), np.c_[res.mean(0), res.std(0, ddof=1), res.min(0), res.max(0)].tolist()
  )


if __name__ == "__main__": main()
