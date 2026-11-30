"""CIFAR-10 loading, observed masks and image display conversion."""

import hashlib
from pathlib import Path
import tarfile
import urllib.request

import numpy as np


CIFAR_URL = (
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
)
CIFAR_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"

CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def _md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cifar10_test_image(index=0, data_dir="data"):
    """
    Return:
        image: float64 array (3, 32, 32), normalized to [-1, 1].
        label: integer class label.

    Downloads the official archive once and verifies its checksum.
    """
    if not 0 <= index < 10000:
        raise ValueError("Test image index must be between 0 and 9999.")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "cifar-10-binary.tar.gz"

    if not archive_path.exists():
        temporary_path = archive_path.with_suffix(".download")

        print("Downloading CIFAR-10...", flush=True)
        try:
            urllib.request.urlretrieve(CIFAR_URL, temporary_path)

            if _md5(temporary_path) != CIFAR_MD5:
                raise RuntimeError("Downloaded archive checksum mismatch.")

            temporary_path.replace(archive_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    if _md5(archive_path) != CIFAR_MD5:
        raise RuntimeError(
            f"Invalid archive: {archive_path}. Delete it and retry."
        )

    # Read only the requested record; do not extract the archive.
    with tarfile.open(archive_path, "r:gz") as archive:
        member = archive.extractfile(
            "cifar-10-batches-bin/test_batch.bin"
        )
        if member is None:
            raise RuntimeError("CIFAR-10 test batch not found.")

        with member:
            member.seek(index * 3073)
            record = np.frombuffer(member.read(3073), dtype=np.uint8)

    if record.size != 3073:
        raise RuntimeError("Incomplete CIFAR-10 image record.")

    label = int(record[0])
    image = record[1:].reshape(3, 32, 32).astype(np.float64)
    image = image / 127.5 - 1.0

    return image, label


def square_observed_mask(image_shape=(3, 32, 32), size=8,position="center"):
    """
    Create a square inpainting mask.

    True: observed pixels.
    False: missing pixels.
    """

    _, height, width = image_shape

    if not 1 <= size <= min(height, width):
        raise ValueError("Invalid mask size.")

    positions = {
        "center": (
            (height - size) // 2,
            (width - size) // 2,
        ),
        "top_left": (0, 0),
        "top_right": (0, width - size),
        "bottom_left": (height - size, 0),
        "bottom_right": (height - size, width - size),
        "top": (0, (width - size) // 2),
        "bottom": (height - size, (width - size) // 2),
        "left": ((height - size) // 2, 0),
        "right": ((height - size) // 2, width - size),
    }

    if isinstance(position, str):
        if position not in positions:
            raise ValueError("Unknown mask position.")

        top, left = positions[position]

    else:
        top, left = position

    if not (
        0 <= top <= height - size
        and 0 <= left <= width - size
    ):
        raise ValueError("Mask is outside the image.")

    mask = np.ones(image_shape, dtype=bool)

    mask[:, top:top + size, left:left + size] = False

    return mask

def make_observation(image, observed_mask):
    """Return the flattened mask and observed values in CHW order."""
    image = np.asarray(image, dtype=np.float64)
    observed_mask = np.asarray(observed_mask)

    if observed_mask.dtype != np.bool_:
        raise TypeError("observed_mask must be boolean.")
    if image.shape != observed_mask.shape:
        raise ValueError("Image and mask shapes differ.")

    flat_mask = observed_mask.reshape(-1).copy()
    observation = image.reshape(-1)[flat_mask].copy()

    return flat_mask, observation


def display_image(values, image_shape=(3, 32, 32)):
    """Convert model coordinates to clipped HWC values for plotting only."""
    image = np.asarray(values).reshape(image_shape)
    return np.clip(
        (image.transpose(1, 2, 0) + 1.0) / 2.0,
        0.0,
        1.0,
    )