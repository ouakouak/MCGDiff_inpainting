import json
from pathlib import Path

import numpy as np
import pytest
import torch

import importlib.util

RUNNER = Path(__file__).resolve().parents[1] / 'studies/experience_c/mask_sizes.py'
spec = importlib.util.spec_from_file_location('mask_sizes', RUNNER)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
Mirror = study.Mirror
make_selection = study.make_selection
validate_selection = study.validate_selection
metrics = study.metrics
run_one = study.run_one

from mcgdiff_inpainting.images import square_observed_mask


class ToyDiffusion:
    """Analytic Gaussian adapter: exercises real MCGdiff without downloading a UNet."""
    alphas_cumprod = np.array([1., .8, .5, .2, .01])

    def transition(self, x, t, t_prev):
        return .7 * x, .1 if t_prev == 0 else .6


def config():
    return dict(N=8, resampling='systematic', ess_threshold=.5,
                timesteps=[4, 3, 2, 1, 0], checkpoint_every=2)


class InterruptAfterCheckpoint(Mirror):
    def upload(self, path):
        if Path(path).name == 'checkpoint.pkl':
            import pickle
            if pickle.loads(Path(path).read_bytes())['smc']['t'] == 3:
                raise KeyboardInterrupt


def test_resume_identical_and_skip(tmp_path):
    image = np.zeros((3, 32, 32))
    straight, resumed = tmp_path / 'straight', tmp_path / 'resumed'
    run_one(ToyDiffusion(), image, 8, 7, straight, config(), Mirror(tmp_path), torch)
    with pytest.raises(KeyboardInterrupt):
        run_one(ToyDiffusion(), image, 8, 7, resumed, config(), InterruptAfterCheckpoint(tmp_path), torch)
    assert not (resumed / 'DONE').exists()
    run_one(ToyDiffusion(), image, 8, 7, resumed, config(), Mirror(tmp_path), torch)
    a, b = np.load(straight / 'final_particles.npz'), np.load(resumed / 'final_particles.npz')
    np.testing.assert_array_equal(a['particles'], b['particles'])
    np.testing.assert_array_equal(a['weights'], b['weights'])
    assert (straight / 'diagnostics.csv').read_bytes() == (resumed / 'diagnostics.csv').read_bytes()
    before = (resumed / 'final_particles.npz').stat().st_mtime_ns
    run_one(ToyDiffusion(), image, 8, 7, resumed, config(), Mirror(tmp_path), torch)
    assert (resumed / 'final_particles.npz').stat().st_mtime_ns == before
    with pytest.raises(ValueError, match='configuration mismatch'):
        run_one(ToyDiffusion(), image, 8, 7, resumed, dict(config(), N=16), Mirror(tmp_path), torch)


def test_manifest_and_tampering():
    records = np.zeros((10000, 3073), dtype=np.uint8)
    records[:, 0] = np.arange(10000) % 10
    selection = make_selection(records, 42)
    assert selection == make_selection(records, 42)
    validate_selection(selection, records)
    selection['images'][0]['sha256'] = 'wrong'
    with pytest.raises(ValueError, match='checksum'):
        validate_selection(selection, records)


def test_error_variance_decomposition():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, 3072))
    weights = rng.dirichlet(np.ones(8))
    mask = square_observed_mask(size=8)
    result = metrics(x, weights, np.zeros((3, 32, 32)), mask)
    assert result['mse_particles_missing'] == pytest.approx(
        result['mse_mean_missing'] + result['variance_missing'])


def test_resume_rejects_different_checkpoint_config(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_one(ToyDiffusion(), np.zeros((3,32,32)), 8, 7, tmp_path,
                config(), InterruptAfterCheckpoint(tmp_path), torch)
    with pytest.raises(ValueError, match='Checkpoint configuration'):
        run_one(ToyDiffusion(), np.zeros((3,32,32)), 8, 7, tmp_path,
                dict(config(), N=16), Mirror(tmp_path), torch)


def test_failed_upload_retries_completed_run(tmp_path):
    class FailDone(Mirror):
        def upload(self, path):
            if Path(path).name == 'DONE':
                raise ConnectionError('simulated S3 interruption')

    image = np.zeros((3, 32, 32))
    with pytest.raises(ConnectionError):
        run_one(ToyDiffusion(), image, 8, 7, tmp_path, config(), FailDone(tmp_path), torch)
    before = (tmp_path / 'final_particles.npz').read_bytes()
    uploaded = []

    class Recorder(Mirror):
        def upload(self, path):
            uploaded.append(Path(path).name)

    run_one(ToyDiffusion(), image, 8, 7, tmp_path, config(), Recorder(tmp_path), torch)
    assert uploaded[-1] == 'DONE'
    assert set(uploaded[:-1]) == {'config.json', 'metrics.json', 'diagnostics.csv', 'final_particles.npz'}
    assert (tmp_path / 'final_particles.npz').read_bytes() == before
