"""Part 2: silhouettes, the pixel score, the motion rhythm score with its chance levels, and the loudness of the music

Silhouettes: crop the masks to the box where the dancers are and resize them to a common size
Pixel score: the IoU of the two silhouettes, frame by frame
Rhythm score: at each frame we measure how much the dancers move, which gives one curve per video, and we compare
the ups and downs of the two curves with a correlation, after aligning them in time
Music: the same correlation on how loud the sound is over time gives the offset between the two videos
"""

import numpy as np

from rpca_dance.evaluation import resize_masks


def dancer_box(masks: np.ndarray, outlier_share: float) -> tuple[int, int, int, int]:
    """Box that holds the dancers over the whole video: (top, bottom, left, right), bottom and right excluded

    We take all dancer pixels of all frames and drop the `outlier_share` most extreme ones on each side
    (percentiles), so a few stray pixels far from the group do not make the box huge
    """
    _, rows, columns = np.nonzero(masks)  # the frame index is not needed
    low = 100 * outlier_share
    high = 100 * (1 - outlier_share)
    top, bottom = np.percentile(rows, [low, high])
    left, right = np.percentile(columns, [low, high])
    return int(top), int(bottom) + 1, int(left), int(right) + 1


def normalize_silhouettes(
    masks: np.ndarray, box: tuple[int, int, int, int], width: int, height: int
) -> np.ndarray:
    """Crop every mask to the dancer box, then resize it to height x width

    Both cameras are fixed but not placed the same way: after this step, the group fills the same frame
    box: (top, bottom, left, right), from dancer_box
    Output: boolean array of shape (T, height, width)
    """
    top, bottom, left, right = box
    cropped = masks[:, top:bottom, left:right]
    return resize_masks(cropped, height, width)


def paired_silhouettes(
    reference_masks: np.ndarray, learner_masks: np.ndarray, start_offset: int, max_shift: int,
    outlier_share: float, width: int, height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop both videos to their dancer box and resize them to width x height

    The box of the reference only uses the reference frames that the offset search can pair with a learner frame
    Output: reference silhouettes, learner silhouettes
    """
    first = max(start_offset - max_shift, 0)
    last = min(start_offset + max_shift + len(learner_masks), len(reference_masks))
    reference_box = dancer_box(reference_masks[first:last], outlier_share)
    learner_box = dancer_box(learner_masks, outlier_share)
    return normalize_silhouettes(reference_masks, reference_box, width, height), normalize_silhouettes(learner_masks, learner_box, width, height)


def iou_per_frame(first_masks: np.ndarray, second_masks: np.ndarray) -> np.ndarray:
    """IoU of each pair of frames: |A and B| / |A or B|, for all frames at once

    Inputs: two boolean arrays of shape (T, height, width)
    Output: T values between 0 (no overlap) and 1 (same silhouette); 1 when both masks are empty
    """
    intersections = np.sum(first_masks & second_masks, axis=(1, 2))
    unions = np.sum(first_masks | second_masks, axis=(1, 2))
    scores = np.ones(len(unions))
    has_dancers = unions > 0
    scores[has_dancers] = intersections[has_dancers] / unions[has_dancers]
    return scores


def overlapping_frames(
    reference: np.ndarray, learner: np.ndarray, offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair learner frame t with reference frame t + offset, and keep the pairs that exist in both videos

    Output: the reference frames, the learner frames, and the reference frame numbers (1 = first frame)
    """
    learner_indices = np.arange(len(learner))
    reference_indices = learner_indices + offset
    inside = (reference_indices >= 0) & (reference_indices < len(reference))
    return reference[reference_indices[inside]], learner[learner_indices[inside]], reference_indices[inside] + 1


def find_offset(
    reference: np.ndarray, learner: np.ndarray, start_offset: int, max_shift: int, min_overlap: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Try every offset from start_offset - max_shift to start_offset + max_shift and keep the best mean IoU

    Offsets that leave fewer than min_overlap pairs of frames are skipped (mean IoU set to -1)
    Output: the best offset, the offsets tried, and the mean IoU of each
    """
    offsets = np.arange(start_offset - max_shift, start_offset + max_shift + 1)
    mean_scores = np.full(len(offsets), -1.0)
    for position, offset in enumerate(offsets):
        reference_part, learner_part, _ = overlapping_frames(reference, learner, int(offset))
        if len(learner_part) >= min_overlap:
            mean_scores[position] = iou_per_frame(reference_part, learner_part).mean()
    best_offset = int(offsets[np.argmax(mean_scores)])
    return best_offset, offsets, mean_scores


def iou_chance_level(
    reference: np.ndarray, learner: np.ndarray, start_offset: int, max_shift: int, min_overlap: int,
    repeats: int, seed: int, percentile: float,
) -> float:
    """Chance level of the pixel score: the same offset search, with the learner frames in a random order

    Each repeat shuffles the learner frames and keeps the best mean IoU over all offsets,
    so we compare "best of all offsets" with "best of all offsets"
    Output: the given percentile of these best values
    """
    random_generator = np.random.default_rng(seed)
    best_values = np.zeros(repeats)
    for repeat in range(repeats):
        shuffled = learner[random_generator.permutation(len(learner))]
        _, _, mean_by_offset = find_offset(reference, shuffled, start_offset, max_shift, min_overlap)
        best_values[repeat] = mean_by_offset.max()
    return float(np.percentile(best_values, percentile))


def motion_curve(silhouettes: np.ndarray, smoothing_window: int) -> np.ndarray:
    """Share of pixels that switch between dancer and background from one frame to the next, smoothed

    Input: boolean silhouettes of shape (T, height, width)
    Output: T - 1 values; value t is the change from frame t + 1 to frame t + 2 (frames counted from 1)
    The curve is averaged over smoothing_window frames; near the start and the end the window is cut,
    so we divide by the number of frames it really holds
    """
    changes = (silhouettes[1:] != silhouettes[:-1]).mean(axis=(1, 2))
    window_sums = np.convolve(changes, np.ones(smoothing_window), mode="same")
    frames_in_window = np.convolve(np.ones(len(changes)), np.ones(smoothing_window), mode="same")
    return window_sums / frames_in_window


def lowest_moments(
    values: np.ndarray, frame_numbers: np.ndarray, count: int, min_gap: int
) -> list[tuple[int, float]]:
    """The `count` lowest values, at least `min_gap` frames apart

    Output: a list of (frame number, value), lowest first
    """
    moments = []
    chosen_frames = []  # the frame numbers already chosen, kept next to moments
    for index in np.argsort(values):
        if len(moments) == 0 or np.min(np.abs(np.array(chosen_frames) - frame_numbers[index])) >= min_gap:
            moments.append((int(frame_numbers[index]), float(values[index])))
            chosen_frames.append(int(frame_numbers[index]))
        if len(moments) == count:
            break
    return moments


def standardize(values: np.ndarray) -> np.ndarray:
    """Subtract the mean and divide by the standard deviation (a flat curve stays at 0)"""
    spread = values.std()
    if spread == 0:
        return np.zeros(len(values))
    return (values - values.mean()) / spread


def curve_correlation(first_curve: np.ndarray, second_curve: np.ndarray) -> float:
    """Correlation of two curves of the same length: 1 = same ups and downs, 0 = no relation, -1 = opposite"""
    return float(np.mean(standardize(first_curve) * standardize(second_curve)))


def find_rhythm_offset(
    reference_curve: np.ndarray, learner_curve: np.ndarray, start_offset: int, max_shift: int, min_overlap: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Try every offset around start_offset and keep the one with the best correlation

    Learner value t is paired with reference value t + offset. Offsets with fewer than min_overlap
    pairs are skipped (correlation set to -1). Also used for the loudness curves of the music
    Output: the best offset, the offsets tried, and the correlation of each
    """
    offsets = np.arange(start_offset - max_shift, start_offset + max_shift + 1)
    correlations = np.full(len(offsets), -1.0)
    for position, offset in enumerate(offsets):
        reference_part, learner_part, _ = overlapping_frames(reference_curve, learner_curve, int(offset))
        if len(learner_part) >= min_overlap:
            correlations[position] = curve_correlation(reference_part, learner_part)
    best_offset = int(offsets[np.argmax(correlations)])
    return best_offset, offsets, correlations


def rhythm_chance_level(
    reference_curve: np.ndarray, learner_curve: np.ndarray, start_offset: int, max_shift: int,
    min_overlap: int, min_circular_shift: int, percentile: float,
) -> float:
    """Chance level: shift the learner curve in a circle, run the same offset search, keep the best correlation

    The circular shift keeps the shape of the curve (its smoothness) but breaks its timing.
    Shifts go from min_circular_shift to length - min_circular_shift
    Output: the given percentile of the best correlations
    """
    shifts = np.arange(min_circular_shift, len(learner_curve) - min_circular_shift + 1)
    best_values = np.zeros(len(shifts))
    for position, shift in enumerate(shifts):
        shifted_curve = np.roll(learner_curve, shift)
        _, _, correlations = find_rhythm_offset(reference_curve, shifted_curve, start_offset, max_shift, min_overlap)
        best_values[position] = correlations.max()
    return float(np.percentile(best_values, percentile))


def local_correlation(reference_part: np.ndarray, learner_part: np.ndarray, window: int) -> np.ndarray:
    """Correlation of the two aligned curves over a sliding window of `window` values

    Output: one value per window position (len - window + 1 values); value i covers values i to i + window - 1
    """
    number_of_windows = len(reference_part) - window + 1
    correlations = np.zeros(number_of_windows)
    for start in range(number_of_windows):
        correlations[start] = curve_correlation(reference_part[start:start + window], learner_part[start:start + window])
    return correlations


def rhythm_score(
    reference_curve: np.ndarray, learner_curve: np.ndarray, start_offset: int, max_shift: int,
    min_overlap: int, local_window: int, number_of_moments: int,
) -> dict:
    """Align the two motion curves, then measure how well they follow each other, over the whole clip and locally

    Curve value t belongs to frame t + 2
    Output: "offset", "score" (best correlation), "offsets_tried", "correlation_by_offset",
    "reference_part", "learner_part", "frame_numbers" (reference frames of the aligned values),
    "local" (sliding correlation), "local_frame_numbers" (frame at the middle of each window), "lost_moments"
    """
    offset, offsets_tried, correlations = find_rhythm_offset(reference_curve, learner_curve, start_offset, max_shift, min_overlap)
    reference_part, learner_part, value_numbers = overlapping_frames(reference_curve, learner_curve, offset)
    frame_numbers = value_numbers + 1  # value t (counted from 1) is the change into frame t + 1
    local = local_correlation(reference_part, learner_part, local_window)
    local_frame_numbers = frame_numbers[local_window // 2:local_window // 2 + len(local)]
    return {
        "offset": offset,
        "score": float(correlations.max()),
        "offsets_tried": offsets_tried,
        "correlation_by_offset": correlations,
        "reference_part": reference_part,
        "learner_part": learner_part,
        "frame_numbers": frame_numbers,
        "local": local,
        "local_frame_numbers": local_frame_numbers,
        "lost_moments": lowest_moments(local, local_frame_numbers, number_of_moments, local_window),
    }


def passage_selection(
    number_of_frames: int, passages_seconds: list[tuple[float, float]], window_start_seconds: float, frames_per_second: int
) -> np.ndarray:
    """Which reference frames fall inside the chosen passages (for example the unison passages)

    Frame k (counted from 1) is at window_start_seconds + (k - 1) / frames_per_second in the video.
    A passage (start, end) keeps the frames with start <= time < end
    Output: boolean array of number_of_frames values; value k - 1 is True when frame k is kept
    """
    frame_times = window_start_seconds + np.arange(number_of_frames) / frames_per_second
    selection = np.zeros(number_of_frames, dtype=bool)
    for start_seconds, end_seconds in passages_seconds:
        selection = selection | ((frame_times >= start_seconds) & (frame_times < end_seconds))
    return selection


def selected_correlation(
    reference_curve: np.ndarray, learner_curve: np.ndarray, offset: int, frame_selection: np.ndarray
) -> float:
    """Rhythm correlation at a known offset (no search), on the selected reference frames only

    frame_selection: boolean array over the reference frames (value k - 1 for frame k), from passage_selection
    """
    reference_part, learner_part, value_numbers = overlapping_frames(reference_curve, learner_curve, offset)
    keep = frame_selection[value_numbers]  # value t (counted from 1) is the change into frame t + 1
    return curve_correlation(reference_part[keep], learner_part[keep])


def selected_chance_level(
    reference_curve: np.ndarray, learner_curve: np.ndarray, offset: int, frame_selection: np.ndarray,
    min_circular_shift: int, percentile: float,
) -> float:
    """Chance level at a known offset: shift the whole learner curve in a circle, then correlate on the same frames

    There is no search, so there is no maximum to take: each shift gives one correlation
    Output: the given percentile of these correlations
    """
    shifts = np.arange(min_circular_shift, len(learner_curve) - min_circular_shift + 1)
    correlations = np.zeros(len(shifts))
    for position, shift in enumerate(shifts):
        shifted_curve = np.roll(learner_curve, shift)
        correlations[position] = selected_correlation(reference_curve, shifted_curve, offset, frame_selection)
    return float(np.percentile(correlations, percentile))


def amplitude_envelope(samples: np.ndarray, sample_rate: int, envelope_rate: int) -> np.ndarray:
    """How loud the sound is over time: mean of |sample| over blocks of 1 / envelope_rate seconds

    Example: at 8000 samples per second and envelope_rate 100, each value is the mean of 80 samples (10 ms)
    """
    block_size = sample_rate // envelope_rate
    number_of_blocks = len(samples) // block_size
    blocks = np.abs(samples[:number_of_blocks * block_size]).reshape(number_of_blocks, block_size)
    return blocks.mean(axis=1)
