"""Train the shipped PLACEHOLDER model on synthetic contours. Usage: PYTHONPATH=. python scripts/train_synthetic.py"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from app import tone_model as TM
from scripts.synth_tones import dataset

Xtr, ytr, _ = dataset(2500, seed=1)
Xte, yte, _ = dataset(600, seed=2)  # different seed = different synthetic speakers
mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
clf = LogisticRegression(C=1.0, max_iter=3000).fit((Xtr - mean) / std, ytr)
pred = clf.predict((Xte - mean) / std)
acc = float((pred == yte).mean())
print("train", len(ytr), "test", len(yte), "synthetic held-out accuracy", round(acc, 3))
print(confusion_matrix(yte, pred))
TM.save("app/models/tone_clf.json", clf, mean, std, {
    "kind": "SYNTHETIC PLACEHOLDER", "trained_on": "synthetic Chao-contour sequences (scripts/synth_tones.py)",
    "n_train": int(len(ytr)), "synthetic_heldout_accuracy": round(acc, 3),
    "warning": "Not trained on real Mandarin speech. Replace with scripts/train_aishell3.py output."})
