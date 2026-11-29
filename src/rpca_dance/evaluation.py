"""Masks from S, the two baselines (classic PCA and the temporal median), the F1 score against the hand-made masks,
and the artificial light changes of the lighting test"""

import itertools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from rpca_dance.video import matrix_to_frames


def foreground_masks(
    foreground_matrix: np.ndarray, frame_height: int, frame_width: int, threshold: float
) -> np.ndarray:
    """A pixel is a dancer pixel when |foreground| > threshold

    Input: a matrix of shape (height * width, T), for example S
    Output: a boolean array of shape (T, height, width)
    """
    foreground_frames = matrix_to_frames(foreground_matrix, frame_height, frame_width)
    return np.abs(foreground_frames) > threshold


def resize_masks(masks: np.ndarray, frame_height: int, frame_width: int) -> np.ndarray:
    """Change the size of binary masks of shape (T, height, width)

    Each new pixel takes the share of dancer pixels it covers (area averaging), and is a dancer pixel if this share is above one half
    """
    resized = []
    for mask in masks:
        shares = cv2.resize(mask.astype(np.float32), (frame_width, frame_height), interpolation=cv2.INTER_AREA)
        resized.append(shares > 0.5)
    return np.stack(resized)


def keep_region(frames: np.ndarray, region: tuple[int, int, int, int] | None) -> np.ndarray:
    """Set everything outside a fixed region of interest to zero (False for masks)

    Used for a learner filmed outdoors: people walking far behind the dancers end up in S, but outside the region
    frames: masks or S, of shape (T, height, width); region: (top, bottom, left, right), bottom and right excluded,
    or None to keep the whole frame
    """
    if region is None:
        return frames
    top, bottom, left, right = region
    inside = np.zeros(frames.shape[1:], dtype=bool)
    inside[top:bottom, left:right] = True
    return frames * inside


def classic_pca(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Classic PCA as a background model: keep the best rank-r approximation of M

    Truncated SVD: L = sum of the first `rank` singular triplets, S = M - L
    It is the best fit in the least-squares sense, so a large outlier pulls L towards it ("blends" into the background)
    Output: L and S
    """
    left_vectors, singular_values, right_vectors_transposed = np.linalg.svd(matrix, full_matrices=False)
    low_rank_part = (left_vectors[:, :rank] * singular_values[:rank]) @ right_vectors_transposed[:rank]
    return low_rank_part, matrix - low_rank_part


def temporal_median(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Background = the median of each pixel over time; foreground = M - background

    Each dancer covers a pixel less than half of the time, so the median gives the empty studio
    Output: L (the median column repeated T times) and S = M - L
    """
    median_background = np.median(matrix, axis=1, keepdims=True)
    low_rank_part = np.repeat(median_background, matrix.shape[1], axis=1)
    return low_rank_part, matrix - low_rank_part


def baseline_masks(matrix: np.ndarray, frame_height: int, frame_width: int, threshold: float, pca_rank: int) -> dict:
    """Masks of the two quick baselines, classic PCA and the temporal median: {method name: masks}

    Both use the same threshold on |S| as Robust PCA, so only the background model changes
    """
    _, pca_foreground = classic_pca(matrix, pca_rank)
    _, median_foreground = temporal_median(matrix)
    return {
        "classic PCA": foreground_masks(pca_foreground, frame_height, frame_width, threshold),
        "temporal median": foreground_masks(median_foreground, frame_height, frame_width, threshold),
    }


def load_ground_truth(ground_truth_dir: Path, frame_height: int, frame_width: int) -> dict:
    """Load the hand-made masks frame_XXXX_mask.png (white dancers on black), at the given size

    Output: a dictionary {frame number: boolean mask of shape (frame_height, frame_width)}
    """
    truth = {}
    for mask_path in sorted(ground_truth_dir.glob("frame_*_mask.png")):
        frame_number = int(mask_path.name.split("_")[1])
        drawn_mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        truth[frame_number] = resize_masks(drawn_mask[np.newaxis], frame_height, frame_width)[0]
    return truth


def f1_score(predicted_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """F1 = 2 TP / (2 TP + FP + FN), where a positive is a dancer pixel

    TP: dancer pixels found, FP: background pixels wrongly marked as dancer,
    FN: dancer pixels missed
    -> 1 is perfect, 0 means no overlap at all
    """
    true_positives = np.sum(predicted_mask & true_mask)
    false_positives = np.sum(predicted_mask & ~true_mask)
    false_negatives = np.sum(~predicted_mask & true_mask)
    denominator = 2 * true_positives + false_positives + false_negatives
    if denominator == 0:
        return 1.0  # no dancer in the truth and none predicted
    return float(2 * true_positives / denominator)


def mean_f1(method_masks: dict, truth: dict) -> dict:
    """Mean F1 of every method over the annotated frames

    method_masks: {method name: boolean masks of shape (T, height, width)}, same size as the truth
    truth: {frame number: boolean mask}, from load_ground_truth
    Output: {method name: mean F1}
    """
    frame_numbers = sorted(truth)
    scores = {name: np.zeros(len(frame_numbers)) for name in method_masks}
    pairs = itertools.product(method_masks, enumerate(frame_numbers))
    for method_name, (position, frame_number) in pairs:
        predicted = method_masks[method_name][frame_number - 1]  # frame 1 is index 0
        scores[method_name][position] = f1_score(predicted, truth[frame_number])
    return {name: float(values.mean()) for name, values in scores.items()}


def lighting_gains(number_of_frames: int, ramp_amplitude: float, step_frames: list[int], step_gain: float) -> dict:
    """Gain of each frame for every artificial light change: one slow ramp, and one sudden drop per step frame

    Ramp: from 1 - amplitude (first frame) to 1 + amplitude (last frame)
    Drop, like a phone's auto-exposure: frames 1 to step_frame keep their brightness, the next ones get step_gain
    Output: {"ramp": gains, "step at 100": gains, ...}, each an array of T gains
    """
    gains = {"ramp": np.linspace(1 - ramp_amplitude, 1 + ramp_amplitude, number_of_frames)}
    for step_frame in step_frames:
        step_gains = np.ones(number_of_frames)
        step_gains[step_frame:] = step_gain
        gains[f"step at {step_frame}"] = step_gains
    return gains


def apply_brightness(matrix: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Multiply each column (frame) of M by its gain, then clip to [0, 1] like a camera would

    A gain g_t on frame t turns the studio b into g_t * b: the background b g^T still has rank 1,
    but it is no longer constant over time
    """
    brighter_matrix = matrix * gains[np.newaxis, :]
    return np.clip(brighter_matrix, 0, 1)
