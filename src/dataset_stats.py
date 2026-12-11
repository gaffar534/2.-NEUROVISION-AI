
import os
import hashlib
from collections import defaultdict

ROOT = "dataset"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

for split in ["train", "test"]:
    print(f"\n========== {split.upper()} ==========")

    for class_name in sorted(os.listdir(os.path.join(ROOT, split))):
        folder = os.path.join(ROOT, split, class_name)

        if not os.path.isdir(folder):
            continue

        hashes = defaultdict(int)
        total = 0

        for filename in os.listdir(folder):
            if not filename.lower().endswith(EXTENSIONS):
                continue

            path = os.path.join(folder, filename)

            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()

            hashes[digest] += 1
            total += 1

        unique = len(hashes)
        repeated = total - unique

        print(f"\nClass: {class_name}")
        print(f"Total images: {total}")
        print(f"Unique images: {unique}")
        print(f"Repeated copies: {repeated}")
