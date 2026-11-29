"""Tests for the silhouettes and the pixel score, and the sanity checks of both part 2 scores on known cases"""

import numpy as np

from rpca_dance.rhythm import (
    comparison_frame_range, dancer_box, find_offset, find_rhythm_offset, iou_chance_level, iou_per_frame,
    lowest_moments, normalize_silhouettes, smoothed_motion_curve,
)


def moving_square_video(number_of_frames: int) -> np.ndarray:
    """Toy masks: a 4 x 4 square that moves one pixel to the right every frame, on a 20 x 40 image"""
    masks = np.zeros((number_of_frames, 20, 40), dtype=bool)
    for frame in range(number_of_frames):
        masks[frame, 8:12, frame:frame + 4] = True
    return masks


def distorted_copy(masks: np.ndarray, shift_pixels: int, erase_share: float, seed: int) -> np.ndarray:
    """A slightly wrong copy: every mask moved shift_pixels to the right, then a random share of its pixels erased"""
    random_generator = np.random.default_rng(seed)
    shifted = np.roll(masks, shift_pixels, axis=2)
    keep = random_generator.random(masks.shape) >= erase_share
    return shifted & keep


def test_iou_per_frame():
    first = np.zeros((2, 1, 4), dtype=bool)
    first[:, 0, :2] = True
    second = first.copy()
    second[1, 0, :] = True  # frame 2: 2 shared pixels out of 4
    assert iou_per_frame(first, second).tolist() == [1.0, 0.5]


def test_box_and_normalization_remove_the_position():
    masks = np.zeros((1, 10, 10), dtype=bool)
    masks[0, 2:6, 3:7] = True
    assert dancer_box(masks, 0.0) == (2, 6, 3, 7)
    assert normalize_silhouettes(masks, dancer_box(masks, 0.0), 8, 8).all()  # the square fills the whole box


def test_comparison_frame_range_is_clipped():
    assert comparison_frame_range(400, 208, start_offset=0, max_shift=40) == (0, 248)
    assert comparison_frame_range(100, 80, start_offset=10, max_shift=40) == (0, 100)


def test_aligned_copy_beats_the_pixel_chance_level():
    reference = moving_square_video(30)
    level, best_values = iou_chance_level(reference, reference, 0, 3, 10, repeats=20, seed=0, percentile=95)
    assert len(best_values) == 20
    assert level < 1.0  # shuffled frames never match as well as the real order


def test_lowest_moments_are_apart():
    values = np.ones(40)
    values[10] = 0.0
    values[11] = 0.1  # too close to the lowest one
    values[30] = 0.2
    moments = lowest_moments(values, np.arange(1, 41), count=2, min_gap=4)
    assert moments == [(11, 0.0), (31, 0.2)]


def test_sanity_checks_of_the_pixel_score():
    reference = moving_square_video(30)
    # 1. the reference against itself: score 1 at offset 0
    offset, _, mean_by_offset = find_offset(reference, reference, 0, 6, 10)
    assert offset == 0 and mean_by_offset.max() == 1.0
    # 2. a copy that starts 3 frames later: the alignment finds the offset 3
    offset, _, _ = find_offset(reference, reference[3:], 0, 6, 10)
    assert offset == 3
    # 3. a distorted copy: the score drops below 1
    _, _, mean_by_offset = find_offset(reference, distorted_copy(reference, 1, 0.2, 0), 0, 6, 10)
    assert mean_by_offset.max() < 1.0


def test_sanity_checks_of_the_rhythm_score():
    random_generator = np.random.default_rng(0)
    reference = random_generator.random((60, 16, 16)) < 0.3  # random silhouettes: the movement changes every frame
    reference_curve = smoothed_motion_curve(reference, 3)
    # 1. the reference against itself: correlation 1 at offset 0
    offset, _, correlations = find_rhythm_offset(reference_curve, reference_curve, 0, 6, 20)
    assert offset == 0 and np.isclose(correlations.max(), 1.0)
    # 2. a copy that starts 3 frames later: the alignment finds the offset 3
    offset, _, _ = find_rhythm_offset(reference_curve, reference_curve[3:], 0, 6, 20)
    assert offset == 3
    # 3. a distorted copy: the correlation drops below 1
    distorted_curve = smoothed_motion_curve(distorted_copy(reference, 1, 0.2, 0), 3)
    _, _, correlations = find_rhythm_offset(reference_curve, distorted_curve, 0, 6, 20)
    assert correlations.max() < 1.0
