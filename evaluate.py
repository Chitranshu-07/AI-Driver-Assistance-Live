"""Measure the model's accuracy on a folder of images, and check the label order.

Usage:
    python evaluate.py <folder>                  # test every image in the folder
    python evaluate.py <folder> --val-split 0.2  # only the validation part Keras held out

The folder must contain one sub-folder per class, for example:
    test/NoEntry/*.jpg
    test/Pedestrian/*.jpg
    ...
Use a TEST folder if you have one. If you only have a training folder, use --val-split 0.2:
Keras' ImageDataGenerator(validation_split=0.2) keeps the LAST 20% of each class folder
(files sorted by name) for validation and trains on the rest, so those images were never trained on.
"""
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

import config
import signs

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

if len(sys.argv) < 2:
    sys.exit("Use: python evaluate.py <folder-with-class-subfolders> [--val-split 0.2]")
root = sys.argv[1]
val_split = None
if "--val-split" in sys.argv:
    val_split = float(sys.argv[sys.argv.index("--val-split") + 1])

classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
print("Folders found (alphabetical):", classes)
print("LABELS in config.py:         ", config.LABELS)
if not classes:
    sys.exit("No class sub-folders found in that folder. Check the path.")
if [c.lower() for c in classes] == [l.lower() for l in config.LABELS]:
    print("Label order: MATCHES\n")
else:
    print("Label order: DOES NOT MATCH -> fix LABELS in config.py\n")

total = correct = 0
per_class = defaultdict(lambda: [0, 0])          # class -> [correct, total]
confusion = Counter()

for cls in classes:
    folder = os.path.join(root, cls)
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(EXTS))
    if val_split:
        names = names[int((1 - val_split) * len(names)):]     # same rule Keras uses for the validation subset
    for name in names:
        img = cv2.imread(os.path.join(folder, name))
        if img is None:
            continue
        x = cv2.cvtColor(cv2.resize(img, (signs.INPUT_SIZE, signs.INPUT_SIZE)), cv2.COLOR_BGR2RGB)
        probs = signs.predict((x.astype(np.float32) / 255.0)[None])[0]
        pred = config.LABELS[int(np.argmax(probs))]
        ok = pred.lower() == cls.lower()
        total += 1
        correct += ok
        per_class[cls][0] += ok
        per_class[cls][1] += 1
        if not ok:
            confusion[(cls, pred)] += 1

if total == 0:
    sys.exit("No images found.")

print(f"Images tested: {total}")
print(f"Overall accuracy: {100 * correct / total:.1f}%\n")
for cls in classes:
    c, t = per_class[cls]
    print(f"  {cls:<12} {c}/{t}  ({100 * c / max(t, 1):.1f}%)")
if confusion:
    print("\nMost common mistakes (true -> predicted):")
    for (t, p), n in confusion.most_common(5):
        print(f"  {t} -> {p}: {n}")