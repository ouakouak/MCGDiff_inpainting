import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mcgdiff_inpainting.images import (
    CLASS_NAMES,
    load_cifar10_test_image,
)

ROOT = Path("/content/MCGDiff_inpainting")
STORAGE = Path("/content/drive/MyDrive/MCGDiff")
DATA_DIR = STORAGE / "data"
SHARED = ROOT / "studies/shared"
SHARED.mkdir(parents=True, exist_ok=True)

manifest_path = SHARED / "cifar10_test_20_seed42.json"
backup_path = STORAGE / "shared" / manifest_path.name
backup_path.parent.mkdir(parents=True, exist_ok=True)

# Télécharge si nécessaire et vérifie l'archive officielle.
load_cifar10_test_image(index=0, data_dir=DATA_DIR)

with tarfile.open(DATA_DIR / "cifar-10-binary.tar.gz", "r:gz") as archive:
    with archive.extractfile("cifar-10-batches-bin/test_batch.bin") as f:
        records = np.frombuffer(f.read(), dtype=np.uint8).reshape(10000, 3073)

# Réutiliser la sélection existante, notamment après une reconnexion Colab.
if manifest_path.exists():
    selection = json.loads(manifest_path.read_text())
elif backup_path.exists():
    selection = json.loads(backup_path.read_text())
else:
    rng = np.random.default_rng(42)
    images = []

    for label, class_name in enumerate(CLASS_NAMES):
        candidates = np.flatnonzero(records[:, 0] == label)
        indices = sorted(rng.choice(candidates, size=2, replace=False).tolist())

        for index in indices:
            images.append({
                "index": index,
                "label": label,
                "class_name": class_name,
                "sha256": hashlib.sha256(
                    records[index, 1:].tobytes()
                ).hexdigest(),
            })

    selection = {
        "schema_version": 1,
        "dataset": "CIFAR-10",
        "split": "test",
        "selection_seed": 42,
        "generator": "numpy.default_rng/PCG64",
        "numpy_version": np.__version__,
        "images": images,
    }

# Vérifier la sélection avant de la sauvegarder.
items = selection["images"]
assert selection["dataset"] == "CIFAR-10"
assert selection["split"] == "test"
assert len(items) == 20
assert len({item["index"] for item in items}) == 20
assert np.bincount([item["label"] for item in items], minlength=10).tolist() == [2] * 10

for item in items:
    record = records[item["index"]]
    assert int(record[0]) == item["label"]
    assert CLASS_NAMES[item["label"]] == item["class_name"]
    assert hashlib.sha256(record[1:].tobytes()).hexdigest() == item["sha256"]

if backup_path.exists():
    assert json.loads(backup_path.read_text()) == selection, (
        "La sélection locale diffère de celle sur Drive."
    )

manifest_path.write_text(json.dumps(selection, indent=2) + "\n")
shutil.copy2(manifest_path, backup_path)

# Planche des 20 images pour le groupe.
fig, axes = plt.subplots(5, 4, figsize=(12, 14))
for ax, item in zip(axes.flat, items):
    image = records[item["index"], 1:].reshape(3, 32, 32)
    ax.imshow(image.transpose(1, 2, 0))
    ax.set_title(f'{item["class_name"]} — #{item["index"]}')
    ax.axis("off")

fig.tight_layout()
gallery_path = SHARED / "cifar10_test_20_seed42.png"
fig.savefig(gallery_path, dpi=150)
plt.close(fig)
shutil.copy2(gallery_path, backup_path.parent / gallery_path.name)
shutil.copy2(Path(__file__), backup_path.parent / Path(__file__).name)

for item in items:
    print(f'{item["class_name"]:12s} index={item["index"]}')

print("\nSélection et aperçu enregistrés dans le dépôt et sur Drive.")
