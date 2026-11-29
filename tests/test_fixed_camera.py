"""Fixed-camera check"""

import numpy as np

from rpca_dance.video import camera_drift


def test_camera_drift_finds_a_slow_pan():
    random_generator = np.random.default_rng(0)
    scene = random_generator.random((40, 60))
    # 4 blocks of 5 frames; the camera moves so the scene goes 2 pixels to the right in the last two blocks
    still = [scene] * 10
    moved = [np.roll(scene, 2, axis=1)] * 10
    shifts = camera_drift(np.stack(still + moved), 5)
    assert np.allclose(shifts[:2], 0, atol=0.1)
    assert np.allclose(shifts[2:, 0], 2, atol=0.1)
