
import os
import hashlib
import numpy as np
from collections import defaultdict

DATASET_DIR = "dataset/train"
SEED = 42
VALIDATION_SPLIT = 0.2
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Reconstruct the sorted file order used by Keras.
file_paths = []

for class_name in sorted(os.listdir(DATASET_DIR)):
    class_dir = os.path.join(DATASET_DIR, class_name)

    if not os.path.isdir(class_dir):
        continue

    for filename in sorted(os.listdir(class_dir)):
        if filename.lower().endswith(EXTENSIONS):
            file_paths.append(
                os.path.join(class_dir, filename)
            )

# Reproduce the deterministic shuffled 80/20 split.
indices = np.arange(len(file_paths))
np.random.RandomState(SEED).shuffle(indices)

split_at = int(len(file_paths) * (1 - VALIDATION_SPLIT))

train_paths = [file_paths[i] for i in indices[:split_at]]
val_paths = [file_paths[i] for i in indices[split_at:]]

def get_hashes(paths):
    groups = defaultdict(list)

    for path in paths:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()

        groups[digest].append(path)

    return groups

train_hashes = get_hashes(train_paths)
val_hashes = get_hashes(val_paths)

overlap = set(train_hashes) & set(val_hashes)

print("\n========== VALIDATION LEAKAGE AUDIT ==========")
print("Total training files:", len(train_paths))
print("Total validation files:", len(val_paths))
print("Unique hashes in training:", len(train_hashes))
print("Unique hashes in validation:", len(val_hashes))
print("Duplicate image groups across train/validation:", len(overlap))

for number, digest in enumerate(sorted(overlap), start=1):
    print(f"\nDuplicate Group {number}")

    for path in train_hashes[digest]:
        print("TRAIN:", path)

    for path in val_hashes[digest]:
        print("VALIDATION:", path)

print("\nAudit completed. No files were modified.")
