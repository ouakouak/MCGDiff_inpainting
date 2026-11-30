"""
CIFAR-10 loading, observed masks and image display conversion.

Provide utilities for loading test images, generating square
inpainting masks, extracting observed coordinates and converting
model outputs into images for visualization.
"""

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
    """
    Compute the MD5 checksum of a file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the file.

    Returns
    -------
    str
        Hexadecimal representation of the MD5 checksum.

    Notes
    -----
    The file is read in blocks of 1 MiB to avoid loading
    the entire file into memory.
    """
    digest = hashlib.md5()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cifar10_test_image(index=0, data_dir="data"):
    """
    Load a single image from the CIFAR-10 test dataset.

    Download the official CIFAR-10 binary archive if it is not
    already available locally, verify its checksum and read
    the requested image without extracting the entire archive.

    Parameters
    ----------
    index : int, optional
        Index of the test image, between 0 and 9999.
        Default is 0.
    data_dir : str or pathlib.Path, optional
        Directory in which the CIFAR-10 archive is stored.
        Default is "data".

    Returns
    -------
    image : numpy.ndarray of shape (3, 32, 32)
        RGB image in CHW (channels, height, width) format,
        with dtype float64 and pixel values normalized to [-1, 1].
    label : int
        Integer class label between 0 and 9.
        The corresponding class name is given by CLASS_NAMES[label].

    Raises
    ------
    ValueError
        If the image index is outside the interval [0, 9999].
    RuntimeError
        If the archive checksum is invalid, the test batch
        cannot be found or the image record is incomplete.

    Notes
    -----
    The complete CIFAR-10 archive is downloaded only once
    and reused in subsequent calls.

    Each binary record contains 3073 bytes: one byte for
    the class label and 3072 bytes for the RGB pixel values.

    Only the requested image record is returned. The full
    dataset is not loaded into memory.

    Pixel values are normalized from [0, 255] to [-1, 1]
    to match the pretrained diffusion model.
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
    Create a square inpainting mask with a configurable position.

    Parameters
    ----------
    image_shape : tuple of int, optional
        Image dimensions in CHW format (channels, height, width).
        Default is (3, 32, 32).
    size : int, optional
        Side length of the missing square in pixels.
        Default is 8.
    position : str or tuple of int, optional
        Position of the missing square.

        Supported predefined positions are:

        - "center"
        - "top_left"
        - "top_right"
        - "bottom_left"
        - "bottom_right"
        - "top"
        - "bottom"
        - "left"
        - "right"

        Alternatively, a tuple (top, left) specifies the
        coordinates of the upper-left corner of the square.

        Default is "center".

    Returns
    -------
    mask : numpy.ndarray
        Boolean array with the same shape as the image.

        True indicates an observed coordinate.
        False indicates a missing coordinate to reconstruct.

    Raises
    ------
    ValueError
        If the mask size is invalid, the predefined position
        is unknown or the square extends outside the image.

    Notes
    -----
    The same spatial mask is applied to all image channels.

    For an RGB image, a square of side length size contains
    3 * size**2 missing coordinates.

    This function is used to investigate the influence of mask
    size and position on MCGdiff performance.

    Examples
    --------
    >>> mask = square_observed_mask(size=8, position="center")
    >>> mask.shape
    (3, 32, 32)

    >>> mask = square_observed_mask(size=8, position="top_left")

    >>> mask = square_observed_mask(size=8, position=(5, 12))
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
    """
    Extract the observed coordinates from an image.

    Flatten the image and its observation mask in CHW order
    and retain only the observed pixel values.

    Parameters
    ----------
    image : array-like
        Original image in CHW format.
    observed_mask : numpy.ndarray
        Boolean mask with the same shape as the image.
        True indicates observed coordinates and False
        indicates missing coordinates.

    Returns
    -------
    flat_mask : numpy.ndarray of shape (d_x,)
        Flattened boolean observation mask, where d_x is
        the total number of image coordinates.
    observation : numpy.ndarray of shape (d_y,)
        Observed pixel values, where d_y is the number
        of True entries in the mask.

    Raises
    ------
    TypeError
        If observed_mask is not a boolean array.
    ValueError
        If the image and mask have different shapes.

    Notes
    -----
    In the noiseless inpainting problem, the observation
    model is y = A x, where A selects the observed
    coordinates of the original image.

    Boolean indexing avoids explicitly constructing the
    observation matrix A.

    For CIFAR-10, d_x = 3072. With an 8 x 8 square mask,
    d_y = 3072 - 3 * 8**2 = 2880.
    """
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
    """
    Convert diffusion model coordinates into a displayable image.

    Reshape the input into CHW format, transpose it into HWC
    format and rescale pixel values for visualization.

    Parameters
    ----------
    values : array-like
        Image coordinates in the diffusion model representation,
        typically normalized to [-1, 1].
    image_shape : tuple of int, optional
        Target image dimensions in CHW format.
        Default is (3, 32, 32).

    Returns
    -------
    numpy.ndarray
        Image in HWC (height, width, channels) format,
        with pixel values clipped to [0, 1].

    Notes
    -----
    The conversion from [-1, 1] to [0, 1] is performed
    using the transformation (x + 1) / 2.

    Clipping ensures compatibility with visualization tools
    such as matplotlib.pyplot.imshow.

    This function is intended for visualization only.
    Quantitative diagnostics and reconstruction metrics should
    use the original model coordinates when evaluating
    the unmodified particle outputs.
    """
    image = np.asarray(values).reshape(image_shape)
    return np.clip(
        (image.transpose(1, 2, 0) + 1.0) / 2.0,
        0.0,
        1.0,
    )