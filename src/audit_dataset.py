
import os
import hashlib
from collections import defaultdict

DATASET_DIR = "dataset"
SPLITS = ["train", "test"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

hash_groups = defaultdict(list)

for split in SPLITS:
    split_path = os.path.join(DATASET_DIR, split)

    for class_name in sorted(os.listdir(split_path)):
        class_path = os.path.join(split_path, class_name)

        if not os.path.isdir(class_path):
            continue

        for filename in os.listdir(class_path):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue

            file_path = os.path.join(class_path, filename)

            with open(file_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()

            hash_groups[file_hash].append(
                (split, class_name, filename)
            )

duplicates = {
    h: files for h, files in hash_groups.items()
    if len(files) > 1
}

print("\n========== DUPLICATE GROUP DETAILS ==========")

for number, files in enumerate(duplicates.values(), start=1):
    splits = {item[0] for item in files}
    classes = {item[1] for item in files}

    print(f"\nDuplicate Group {number}")
    print("Classes:", ", ".join(sorted(classes)))
    print("Splits:", ", ".join(sorted(splits)))

    for split, class_name, filename in files:
        print(f"  {split}/{class_name}/{filename}")

print("\nTotal duplicate groups:", len(duplicates))
print("Audit completed. No files were modified.")
