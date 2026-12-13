"""
Experiment C: compare the resampling schemes of ``particles`` inside MCGdiff.

The four schemes offered by ``particles`` (multinomial, residual, stratified,
systematic) are run on the same noiseless inpainting task, with a fixed number
of particles and several random seeds. Everything except the scheme is held
equal, so differences between schemes measure the extra noise each one adds
when it selects ancestors.

Why resampling is forced
------------------------
MCGdiff is a fully adapted auxiliary particle filter (the Feynman-Kac model
defines ``logeta``). After each resampling step the importance weights are
uniform, so the standard ESS is about N at every step for every scheme and
cannot tell the schemes apart. In addition, ``particles`` only resamples when
``aux_ESS < N * ESSrmin``. With the default ``ESSrmin = 0.5`` each scheme
would resample at different moments, so the comparison would not be fair.
Setting ``ESSrmin = 1.0`` makes every transition resample (the auxiliary
weights are never exactly uniform), so all schemes resample at the same steps.
The recorded ``n_resampled`` must therefore equal ``n_transitions``.

Measures saved for each run
---------------------------
- ``log_norm_const``: the estimate ``smc.logLt`` of the log normalising
  constant. Its spread across seeds, for each scheme, is the main result.
- ``final_lineages``, ``collapse_step``, ``mean_unique_parents``: genealogical
  diversity of the particle system.
- ``within_filter_var``: weighted variance of the hidden pixels in one run.
- ``n_resampled``: number of transitions that resampled (forcing check).

Two studies
-----------
- Default: one image (CIFAR-10 test image 6) and 30 seeds per scheme. This is
  the detailed study of the variability across seeds.
- ``--images``: test images taken from the selection shared by the group (two
  per class, drawn with seed 42, listed in
  ``studies/shared/cifar10_test_20_seed42.json``), with seeds 0 to 4. By
  default one image per class is used, the first of its class in the file
  (10 images, 200 runs); ``--per-class 2`` uses all 20. It checks that the
  conclusions do not depend on one image. Each image is checked against the
  hash stored in the selection.

Reproducibility
---------------
Every run sets the NumPy and PyTorch seeds, and cuDNN is asked for
deterministic algorithms, so the same command on the same hardware and
software gives the same numbers. Each summary records the git commit, the
library versions, the device and the batch size, since another GPU or
library version can change the last digits (not the statistics).

Seeds form the outer loop, so each finished seed gives a complete set across
the schemes (and across the images with ``--images``): if the study has to
stop early, the finished part is still balanced. Each run is saved as soon as
it ends, and finished runs are skipped when the script is restarted. A run in
progress is checkpointed every 25 diffusion steps and resumes from its last
checkpoint, which makes the study safe against Google Colab disconnections
when the results live on Drive.

Usage (from the root of the repository)::

    python studies/experience_c/resampling_methods.py --smoke    # quick check
    python studies/experience_c/resampling_methods.py            # image 6
    python studies/experience_c/resampling_methods.py --images   # 10 images
    python studies/experience_c/resampling_methods.py --out-dir /some/folder

Results go to ``results/experiment_c`` and ``results/experiment_c_images``
(ignored by Git), or to Google Drive on Colab and ``/kaggle/working`` on
Kaggle; see ``default_results_dir``.

If the process stops, run the same command again: it resumes where it ended.
"""

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import particles
import torch

from mcgdiff_inpainting.diagnostics import SMCDiagnostics
from mcgdiff_inpainting.diffusion import Diffusion, make_timesteps
from mcgdiff_inpainting.images import (
    load_cifar10_test_image,
    make_observation,
    square_observed_mask,
)
from mcgdiff_inpainting.mcgdiff import MCGdiff

# Root of the repository: studies/experience_c/ is two levels below it.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "src" / "data"  # CIFAR-10 archive, shared with the other studies

# Image, mask and diffusion settings shared with the other experiments.
CONFIG = {
    "image_index": 6,
    "mask_size": 8,
    "mask_position": "top_left",
    "n_steps": 100,
    "eta": 1.0,
    "final_std": 0.01,
}
RESAMPLING_METHODS = ["multinomial", "residual", "stratified", "systematic"]
N = 64  # fixed number of particles
# 30 seeds: the differences between schemes are small, and a power analysis on a
# first run with 10 seeds showed that 10 detect the multinomial/systematic gap in
# the variance of logLt only about 40% of the time (about 80% with 30).
# Seeds are consecutive, so seeds 0-9 are shared with the other experiments.
SEEDS = list(range(30))
ESSRMIN = 1.0  # resample at every transition (see the module docstring)
BATCH_SIZE = 8
CHECKPOINT_EVERY = 25  # diffusion steps

# Study on the images shared by the group (--images).
SHARED_IMAGES = ROOT / "studies" / "shared" / "cifar10_test_20_seed42.json"
# Images per class, taken in the order of the shared file. The file holds two
# random images per class; the first of each class is itself a random image, so
# this rule picks 10 images fixed in advance, common to the whole group.
IMAGES_PER_CLASS = 1
# Seeds per image, run as the outer loop: the study can be stopped after any
# complete seed. Variances are then pooled across images (about 4 degrees of
# freedom per image and scheme with 5 seeds, 40 in total over 10 images).
IMAGES_N_SEEDS = 5
# Particles per network call. The network is evaluated two or three times on
# all particles at each diffusion step; one call of 64 instead of eight calls
# of 8 should use the GPU better (same computation, tiny rounding differences).
# Not part of the saved settings, so it can be changed between restarts.
IMAGES_BATCH_SIZE = 64

# Smaller settings used by --smoke to check the whole pipeline quickly.
SMOKE_N_STEPS = 10
SMOKE_N = 16
SMOKE_SEEDS = [0]
SMOKE_N_IMAGES = 2

# Results location: Google Drive on Colab (survives a runtime reset), the
# output folder on Kaggle (kept by "Save & Run All"), the repository otherwise.
DRIVE_ROOT = Path("/content/drive/MyDrive")
KAGGLE_ROOT = Path("/kaggle/working")
# Folder names. Local runs follow the group convention (results/experiment_c...).
# On Drive and Kaggle the names used by the runs already made are kept, so
# those results stay readable without moving anything.
LOCAL_NAMES = {False: "experiment_c", True: "experiment_c_images"}
REMOTE_NAMES = {False: "resampling_study", True: "resampling_images"}
MODEL_ID = "google/ddpm-cifar10-32"


def running_on_kaggle():
    """
    Tell whether the code runs in a Kaggle notebook.

    Returns
    -------
    bool
        True when the Kaggle kernel environment variable is set.
    """
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def running_on_colab():
    """
    Tell whether the code runs on Google Colab.

    Returns
    -------
    bool
        True on a Colab runtime, including in a ``!python`` subprocess
        launched from a Colab notebook.
    """
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def default_results_dir(images=False):
    """
    Return the default folder of a full study.

    Parameters
    ----------
    images : bool, optional
        True for the study on the 20 shared images, False (default) for the
        study on image 6.

    Returns
    -------
    pathlib.Path
        ``MyDrive/mcgdiff/results/<remote>`` on Colab,
        ``/kaggle/working/results/<remote>`` on Kaggle, where ``<remote>`` is
        ``resampling_study`` or ``resampling_images``, and
        ``results/experiment_c`` or ``results/experiment_c_images`` at the
        root of the repository elsewhere.

    Raises
    ------
    SystemExit
        On Colab when Google Drive is not mounted: results written to the
        runtime disk would be lost at the next disconnection.
    """
    name = REMOTE_NAMES[images]
    if running_on_kaggle():
        return KAGGLE_ROOT / "results" / name
    if not running_on_colab():
        return ROOT / "results" / LOCAL_NAMES[images]
    if not DRIVE_ROOT.is_dir():
        raise SystemExit(
            "Google Drive is not mounted. Run "
            "`from google.colab import drive; drive.mount('/content/drive')` "
            "first, or pass --out-dir explicitly."
        )
    return DRIVE_ROOT / "mcgdiff" / "results" / name


def smoke_dir(results_dir):
    """
    Return the folder used by ``--smoke`` next to a results folder.

    Parameters
    ----------
    results_dir : pathlib.Path
        Folder of the full study.

    Returns
    -------
    pathlib.Path
        Sibling folder whose name ends with ``_smoke``, so that smoke
        results never mix with the full study.
    """
    return results_dir.with_name(results_dir.name + "_smoke")


def run_stem(out_dir, resampling, seed, image_index=None):
    """
    Return the common path, without suffix, of the files of one run.

    Parameters
    ----------
    out_dir : pathlib.Path
        Results folder.
    resampling : str
        Name of the resampling scheme.
    seed : int
        Random seed of the run.
    image_index : int, optional
        CIFAR-10 test index, given in the study on several images only.

    Returns
    -------
    pathlib.Path
        For example ``out_dir / "stratified_seed03"``, or
        ``out_dir / "img0885_stratified_seed03"`` with an image index; the
        run writes ``.json``, ``.csv``, ``.npz`` and, while running,
        ``.ckpt`` files.
    """
    prefix = "" if image_index is None else f"img{image_index:04d}_"
    return out_dir / f"{prefix}{resampling}_seed{seed:02d}"


def load_shared_images(path, data_dir, per_class=IMAGES_PER_CLASS):
    """
    Load images of the group's shared selection and check them.

    Parameters
    ----------
    path : pathlib.Path
        Selection file (``cifar10_test_20_seed42.json``): CIFAR-10 test
        indices, labels and SHA-256 hashes of the raw pixel bytes.
    data_dir : pathlib.Path
        Folder of the CIFAR-10 archive.
    per_class : int, optional
        Number of images kept per class: the first ones of their class, in
        the order of the file (default ``IMAGES_PER_CLASS``).

    Returns
    -------
    list of (int, str, numpy.ndarray)
        Index, class name and image (shape (3, 32, 32), values in [-1, 1])
        for each kept image, in the order of the file.

    Raises
    ------
    SystemExit
        If an image or its label does not match the selection, so that every
        member of the group works on exactly the same data.

    Notes
    -----
    ``load_cifar10_test_image`` checks the MD5 of the whole archive at every
    call (about 10 s). It is called once, for the download and the check;
    the test batch is then read once and converted the same way
    (``pixels / 127.5 - 1``).
    """
    selection = json.loads(path.read_text())
    items, kept = [], {}
    for item in selection["images"]:
        kept[item["label"]] = kept.get(item["label"], 0) + 1
        if kept[item["label"]] <= per_class:
            items.append(item)
    load_cifar10_test_image(index=items[0]["index"], data_dir=data_dir)
    archive_path = Path(data_dir) / "cifar-10-binary.tar.gz"
    with (
        tarfile.open(archive_path, "r:gz") as archive,
        archive.extractfile("cifar-10-batches-bin/test_batch.bin") as member,
    ):
        records = np.frombuffer(member.read(), dtype=np.uint8).reshape(-1, 3073)

    images = []
    for item in items:
        record = records[item["index"]]
        digest = hashlib.sha256(record[1:].tobytes()).hexdigest()
        if digest != item["sha256"] or int(record[0]) != item["label"]:
            raise SystemExit(f"Image {item['index']} does not match {path.name}.")
        image = record[1:].reshape(3, 32, 32).astype(np.float64) / 127.5 - 1.0
        images.append((item["index"], item["class_name"], image))
    return images


def model_revision():
    """
    Return the revision of the pretrained model found in the local cache.

    Returns
    -------
    str or None
        Commit hash of ``google/ddpm-cifar10-32`` in the Hugging Face cache
        (the folder name under ``snapshots``), or None if it is not cached.
    """
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(MODEL_ID, "model_index.json")
    except ImportError:
        return None
    return Path(path).parent.name if isinstance(path, str) else None


def environment(device, batch_size):
    """
    Describe the code and software that produced a run.

    Parameters
    ----------
    device : torch.device or str
        Device used by the diffusion model.
    batch_size : int
        Particles per network call.

    Returns
    -------
    dict
        Git commit of the repository (None outside a git checkout), model
        revision, library versions, GPU name (or ``"cpu"``) and batch size. Stored in each
        summary so that a result can be traced and reproduced.
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "git_commit": commit,
        "model_revision": model_revision(),
        "torch_version": torch.__version__,
        "particles_version": getattr(particles, "__version__", None),
        "numpy_version": np.__version__,
        "device": gpu if str(device) != "cpu" else "cpu",
        "batch_size": batch_size,
    }


def save_checkpoint(path, settings, smc, diagnostics, elapsed):
    """
    Save the state of a run in progress, atomically.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint file (``.ckpt``).
    settings : dict
        Settings of the run, checked again when resuming.
    smc : particles.SMC
        Filter in progress. Its Feynman-Kac model (which holds the
        network) is left out; it is rebuilt when resuming.
    diagnostics : SMCDiagnostics
        Diagnostics collected so far, including the lineage tracker.
    elapsed : float
        Computing time spent so far, in seconds.

    Notes
    -----
    The NumPy and PyTorch random states are saved too, so a resumed run
    draws the same numbers as an uninterrupted one.
    """
    state = {
        "settings": settings,
        "smc": {key: value for key, value in vars(smc).items() if key != "fk"},
        "diagnostics": diagnostics,
        "elapsed": elapsed,
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    # Write to a temporary file first, so a crash cannot leave half a file.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump(state, file)
    os.replace(temporary, path)


def run_with_checkpoints(
    diffusion, image, mask, N, seed, resampling, path, every, config=CONFIG
):
    """
    Run MCGdiff once, resumable from a checkpoint.

    Same steps as ``experiments.run_mcgdiff``, except that resampling is
    forced at every transition (``ESSrmin=ESSRMIN``) and that the state is
    checkpointed every ``every`` diffusion steps.

    Parameters
    ----------
    diffusion : Diffusion
        Pretrained diffusion model, shared by all runs.
    image : numpy.ndarray of shape (3, 32, 32)
        Original image, in [-1, 1].
    mask : numpy.ndarray of shape (3, 32, 32)
        Boolean mask, True for observed coordinates.
    N : int
        Number of particles.
    seed : int
        Random seed for NumPy and PyTorch.
    resampling : str
        Resampling scheme passed to ``particles.SMC``.
    path : pathlib.Path
        Checkpoint file. Loaded if it exists, then overwritten.
    every : int
        Number of diffusion steps between two checkpoints.
    config : dict, optional
        Image, mask and diffusion settings of the run (default ``CONFIG``).

    Returns
    -------
    dict
        Same keys as ``experiments.run_mcgdiff``: ``smc``, ``particles``,
        ``weights``, ``timesteps``, ``elapsed`` and ``diagnostics``.

    Raises
    ------
    SystemExit
        If the checkpoint was written with other settings.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    flat_mask, y = make_observation(image, mask)
    timesteps = make_timesteps(n_steps=config["n_steps"])
    fk = MCGdiff(diffusion, y, flat_mask, timesteps)
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=resampling,
        ESSrmin=ESSRMIN,
        store_history=False,
    )
    diagnostics = SMCDiagnostics(N)
    elapsed = 0.0
    settings = {
        **config,
        "N": N,
        "seed": seed,
        "resampling": resampling,
        "ESSrmin": smc.ESSrmin,
    }

    # Only load checkpoints written by this script (pickle can run code).
    if path.exists():
        with path.open("rb") as file:
            state = pickle.load(file)
        if state["settings"] != settings:
            raise SystemExit(f"{path} was made with other settings. Delete it.")
        vars(smc).update(state["smc"])
        diagnostics = state["diagnostics"]
        elapsed = state["elapsed"]
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        print(f"     resuming after step {smc.t - 1}", flush=True)

    start = perf_counter()
    for _ in smc:
        k = smc.t - 1  # step just completed
        diagnostics.update(smc=smc, k=k, diffusion_t=timesteps[k])
        if k and k % every == 0 and k < config["n_steps"]:
            total = elapsed + perf_counter() - start
            save_checkpoint(path, settings, smc, diagnostics, total)
            print(f"     checkpoint at step {k}", flush=True)

    return {
        "smc": smc,
        "particles": smc.X.copy(),
        "weights": smc.W.copy(),
        "timesteps": np.asarray(timesteps),
        "elapsed": elapsed + perf_counter() - start,
        "diagnostics": diagnostics.to_dataframe(),
    }


def summarize(result, hidden, truth, N, seed, resampling, config=CONFIG):
    """
    Compute the scalar measures of one run.

    Parameters
    ----------
    result : dict
        Output of ``run_with_checkpoints``.
    hidden : numpy.ndarray of shape (3072,)
        Boolean mask of the hidden (missing) coordinates.
    truth : numpy.ndarray
        Original values of the hidden coordinates.
    N : int
        Number of particles.
    seed : int
        Random seed of the run.
    resampling : str
        Resampling scheme of the run, used as grouping key.
    config : dict, optional
        Image, mask and diffusion settings of the run (default ``CONFIG``).

    Returns
    -------
    dict
        JSON-serialisable summary. Pixel measures use hidden pixels only.

    Notes
    -----
    ``mse_hidden`` measures closeness to the original image, not the
    accuracy of the posterior approximation. ``mean_unique_parents`` is the
    average number of distinct ancestors chosen at a resampling step; it is
    the most direct trace of the noise added by a scheme.
    """
    X = result["particles"][:, hidden]
    W = result["weights"]
    df = result["diagnostics"]

    mean = W @ X
    variance = W @ (X - mean) ** 2
    collapsed = df.loc[df["unique_lineages"] == 1, "step"]
    transitions = df.iloc[1:]  # step 0 is the initialisation

    return {
        **config,
        "N": N,
        "seed": seed,
        "resampling": resampling,
        "resampling_rule": "aux ESS < N * ESSrmin",
        "ESSrmin": result["smc"].ESSrmin,
        "elapsed_s": float(result["elapsed"]),
        "log_norm_const": float(result["smc"].logLt),
        "mse_hidden": float(np.mean((mean - truth) ** 2)),
        "within_filter_var": float(variance.mean()),
        "mean_aux_ess_ratio": float(transitions["aux_ess_normalized"].mean()),
        "mean_unique_parents": float(transitions["unique_parents"].mean()),
        "final_lineages": int(df["unique_lineages"].iloc[-1]),
        "collapse_step": int(collapsed.iloc[0]) if len(collapsed) else None,
        "n_transitions": len(transitions),
        "n_resampled": int(transitions["resampled"].sum()),
        "final_ess": float(result["smc"].wgts.ESS),
    }


def check_saved_settings(summary_path, expected):
    """
    Stop if a finished run was made with other settings.

    Parameters
    ----------
    summary_path : pathlib.Path
        JSON summary of a finished run.
    expected : dict
        Settings that the saved summary must match.

    Raises
    ------
    SystemExit
        If any setting differs, to avoid mixing incompatible results.
    """
    saved = json.loads(summary_path.read_text())
    if any(saved.get(key) != value for key, value in expected.items()):
        raise SystemExit(
            f"{summary_path} was made with other settings. "
            "Move the old results or use --out-dir."
        )


def parse_args():
    """
    Read the command-line options.

    Returns
    -------
    argparse.Namespace
        ``smoke`` (bool), ``images`` (bool), ``per_class`` (int),
        ``n_seeds`` (int),
        ``batch_size`` (int or None) and ``out_dir`` (pathlib.Path or None).
    """
    parser = argparse.ArgumentParser(
        description="Experiment C: compare the resampling schemes of MCGdiff."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"quick check: N={SMOKE_N}, {SMOKE_N_STEPS} steps, one seed, "
        f"all four schemes ({SMOKE_N_IMAGES} images with --images)",
    )
    parser.add_argument(
        "--images",
        action="store_true",
        help="run on images of the selection shared by the group instead of image 6",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=IMAGES_PER_CLASS,
        help=f"images per class with --images (default {IMAGES_PER_CLASS}: "
        "the first image of each class in the shared file; 2 = all 20)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=IMAGES_N_SEEDS,
        help=f"seeds per image with --images (default {IMAGES_N_SEEDS}); "
        "seeds 0, 1, ... are run in this order",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"particles per network call (default {BATCH_SIZE}, "
        f"{IMAGES_BATCH_SIZE} with --images)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="results folder (default: Google Drive on Colab, /kaggle/working "
        "on Kaggle, results/experiment_c otherwise; '_smoke' is appended with "
        "--smoke)",
    )
    return parser.parse_args()


def main():
    """Run every (seed, image, scheme) triple that is not finished yet."""
    args = parse_args()

    out_dir = args.out_dir or default_results_dir(images=args.images)
    n_particles = N
    if args.images:
        seeds, batch_size = list(range(args.n_seeds)), IMAGES_BATCH_SIZE
        images = load_shared_images(SHARED_IMAGES, DATA_DIR, args.per_class)
    else:
        seeds, batch_size = SEEDS, BATCH_SIZE
        image, _ = load_cifar10_test_image(
            index=CONFIG["image_index"], data_dir=DATA_DIR
        )
        images = [(CONFIG["image_index"], None, image)]
    batch_size = args.batch_size or batch_size
    if args.smoke:
        CONFIG["n_steps"] = SMOKE_N_STEPS
        n_particles, seeds = SMOKE_N, SMOKE_SEEDS
        images = images[:SMOKE_N_IMAGES]
        if args.out_dir is None:
            out_dir = smoke_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Results:", out_dir.resolve(), flush=True)

    # The same hidden square for every image.
    mask = square_observed_mask(
        image_shape=images[0][2].shape,
        size=CONFIG["mask_size"],
        position=CONFIG["mask_position"],
    )
    hidden = ~mask.reshape(-1)

    # Same numbers for the same command on the same hardware and software.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    diffusion = Diffusion(
        eta=CONFIG["eta"], final_std=CONFIG["final_std"], batch_size=batch_size
    )
    run_environment = environment(diffusion.device, batch_size)
    print(
        "Device:",
        diffusion.device,
        "| particles per network call:",
        batch_size,
        flush=True,
    )

    for seed in seeds:
        for index, _, image in images:
            config = {**CONFIG, "image_index": index}
            truth = image.reshape(-1)[hidden]
            expected = {**config, "N": n_particles, "ESSrmin": ESSRMIN}
            for resampling in RESAMPLING_METHODS:
                name = f"{resampling} seed={seed}"
                if args.images:
                    name += f" image={index}"
                stem = run_stem(
                    out_dir, resampling, seed, index if args.images else None
                )
                summary_path = stem.with_suffix(".json")
                # The JSON is written last, so it marks a complete run.
                if summary_path.exists():
                    check_saved_settings(summary_path, expected)
                    print(f"Skip {name} (already saved)", flush=True)
                    continue

                print(f"Run  {name} ...", flush=True)
                checkpoint = stem.with_suffix(".ckpt")
                result = run_with_checkpoints(
                    diffusion,
                    image,
                    mask,
                    n_particles,
                    seed,
                    resampling,
                    checkpoint,
                    CHECKPOINT_EVERY,
                    config,
                )

                np.savez_compressed(
                    stem.with_suffix(".npz"),
                    particles=result["particles"],
                    weights=result["weights"],
                    timesteps=result["timesteps"],
                    image=image,
                    mask=mask,
                )
                result["diagnostics"].to_csv(stem.with_suffix(".csv"), index=False)
                summary = summarize(
                    result, hidden, truth, n_particles, seed, resampling, config
                )
                summary.update(run_environment)
                summary_path.write_text(json.dumps(summary, indent=2))
                checkpoint.unlink(missing_ok=True)

                print(
                    f"     saved in {summary['elapsed_s'] / 60:.1f} min, "
                    f"resampled {summary['n_resampled']}/"
                    f"{summary['n_transitions']} transitions, "
                    f"logLt = {summary['log_norm_const']:.2f}",
                    flush=True,
                )
                if summary["n_resampled"] != summary["n_transitions"]:
                    print("     WARNING: resampling was not forced at every step.")


if __name__ == "__main__":
    main()
