"""Tests for notebook_data/: what is saved is read back in the same form"""

import numpy as np

from rpca_dance.walkthrough import PART_C_CURVES, read_part_b, read_part_c, save_part_b, write_json


def test_part_b_round_trip(tmp_path):
    frames = np.random.default_rng(0).random((4, 3, 5))
    part_b = {
        "largest_drift": 0.5,
        "runs": {"noise": {"rank": 364}, "candes": {"rank": 45}},
        "lighting_f1": {"original": {"Robust PCA": 0.7}},
        "shown_frame_numbers": [45, 134, 267, 356],
        "shown_frames": frames,
        "shown_masks": {"noise": frames > 0.9, "candes": frames > 0.5},
    }
    save_part_b(part_b, tmp_path)
    read_back = read_part_b(tmp_path)
    assert read_back["runs"]["candes"]["rank"] == 45
    assert read_back["shown_frame_numbers"] == [45, 134, 267, 356]
    assert np.allclose(read_back["shown_frames"], frames)
    assert np.array_equal(read_back["shown_masks"]["candes"], frames > 0.5)


def test_part_c_curves_come_back_as_arrays(tmp_path):
    part_c = {"search": {}, "rhythm": {"lost_moments": [(269, -0.88)]}}
    for group, key in PART_C_CURVES:
        part_c[group][key] = np.arange(3) * 0.5
    write_json(part_c, tmp_path / "part_c.json")
    read_back = read_part_c(tmp_path)
    assert isinstance(read_back["rhythm"]["local"], np.ndarray)
    assert np.allclose(read_back["search"]["correlation_by_offset"], [0.0, 0.5, 1.0])
    assert read_back["rhythm"]["lost_moments"][0] == [269, -0.88]
