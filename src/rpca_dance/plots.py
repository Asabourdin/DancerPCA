"""Figures, side-by-side montages, GIF/MP4 export"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_frame_image(frame: np.ndarray, output_path: Path, upscale_factor: int = 1) -> None:
    """Save one grayscale frame (values in [0, 1]) as a PNG file"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pixel_values = np.clip(frame, 0.0, 1.0) * 255
    image = Image.fromarray(pixel_values.astype(np.uint8))
    new_size = (image.width * upscale_factor, image.height * upscale_factor) #upscale_factor makes the image bigger so it is easier to look at
    image = image.resize(new_size, Image.Resampling.NEAREST)
    image.save(output_path)


def plot_frame_differences(
    frame_differences: np.ndarray, frames_per_second: int, output_path: Path
) -> None:
    """Plot the frame-to-frame differences over time, with their median as a dashed line"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(1, len(frame_differences) + 1) / frames_per_second
    figure, axis = plt.subplots(figsize=(8, 3))
    axis.plot(times, frame_differences, color="black", linewidth=1)
    axis.axhline(np.median(frame_differences), color="gray", linestyle="--", label="median")
    axis.set_xlabel("time in the window (seconds)")
    axis.set_ylabel("mean |frame t+1 - frame t|")
    axis.set_ylim(bottom=0)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_history(
    history: dict, key: str, label: str, output_path: Path, log_scale: bool = False
) -> None:
    """Plot one quantity of a Robust PCA history (for example "errors" or "objective") against the iteration"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = history[key]
    iterations = np.arange(1, len(values) + 1)
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.plot(iterations, values, color="black", marker="o", markersize=3)
    if log_scale:
        axis.set_yscale("log")
    axis.set_xlabel("iteration")
    axis.set_ylabel(label)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_success_maps(
    success_maps: list[np.ndarray], titles: list[str],
    rank_ratios: np.ndarray, sparsities: np.ndarray, output_path: Path,
) -> None:
    """Draw one phase transition diagram per map, side by side

    Each map has shape (number of rank ratios, number of sparsities), values in [0, 1]
    White = every trial succeeded, black = every trial failed
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    number_of_maps = len(success_maps)
    figure, axes = plt.subplots(1, number_of_maps, figsize=(5 * number_of_maps, 4.5), squeeze=False, layout="constrained")
    for axis, success_map, title in zip(axes[0], success_maps, titles):
        image = axis.imshow(success_map, origin="lower", cmap="gray", vmin=0, vmax=1)
        axis.set_xticks(range(len(sparsities)), [f"{value:.2f}" for value in sparsities], rotation=90)
        axis.set_yticks(range(len(rank_ratios)), [f"{value:.2f}" for value in rank_ratios])
        axis.set_xlabel("sparsity rho (share of corrupted entries)")
        axis.set_ylabel("rank ratio r / n")
        axis.set_title(title)
    figure.colorbar(image, ax=axes[0].tolist(), label="share of successful trials")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_solver_times(timings: dict, output_path: Path) -> None:
    """Plot the run time of our solver and of CVXPY against the matrix size (log scale)"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.plot(timings["sizes"], timings["our_time"], color="black", marker="o", label="our FISTA solver")
    axis.plot(timings["sizes"], timings["cvxpy_time"], color="gray", marker="s", linestyle="--", label="CVXPY (SDP)")
    axis.set_yscale("log")
    axis.set_xlabel("matrix size n (n x n)")
    axis.set_ylabel("run time (seconds)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def build_montage_frames(
    original: np.ndarray, background: np.ndarray, dancers: np.ndarray, masks: np.ndarray, dancer_gain: float
) -> np.ndarray:
    """Put four videos side by side: original | background L | dancers |S| | mask

    All inputs have shape (T, height, width). |S| is multiplied by dancer_gain so it is easier to see
    Output: an array of shape (T, height, 4 * width) with values in [0, 1]
    """
    visible_dancers = np.clip(np.abs(dancers) * dancer_gain, 0, 1)
    panels = [np.clip(original, 0, 1), np.clip(background, 0, 1), visible_dancers, masks.astype(float)]
    return np.concatenate(panels, axis=2)


def save_montage_image(montage_frames: np.ndarray, frame_indices: list[int], output_path: Path) -> None:
    """Stack a few montage frames (one per row) and save them as one PNG, 2 times larger"""
    stacked_rows = np.concatenate(montage_frames[frame_indices], axis=0)
    save_frame_image(stacked_rows, output_path, upscale_factor=2)


def side_by_side(videos: list[np.ndarray]) -> np.ndarray:
    """Put videos of the same length and height next to each other, with a thin white line between them

    Each video has shape (T, height, width) with values in [0, 1] (masks are turned into 0 and 1)
    Output: one video of shape (T, height, total width)
    """
    number_of_frames, height, _ = videos[0].shape
    separator = np.ones((number_of_frames, height, 2))
    panels = []
    for video in videos:
        panels.append(np.clip(video.astype(float), 0, 1))
        panels.append(separator)
    return np.concatenate(panels[:-1], axis=2)


def upscale_video(video: np.ndarray, factor: int) -> np.ndarray:
    """Make every frame `factor` times larger by repeating each pixel (no smoothing)"""
    taller = np.repeat(video, factor, axis=1)
    return np.repeat(taller, factor, axis=2)


def save_montage_gif(montage_frames: np.ndarray, frames_per_second: int, output_path: Path) -> None:
    """Save the montage frames as an animated GIF, at the speed of the sampled video"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for frame in montage_frames:
        pixel_values = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        images.append(Image.fromarray(pixel_values))
    duration_ms = int(1000 / frames_per_second)
    images[0].save(output_path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)


def plot_mask_grid(
    mask_rows: list[np.ndarray], row_titles: list[str], frame_indices: list[int], output_path: Path,
    frame_numbers: list[int] | None = None,
) -> None:
    """Grid of masks: one row per method or setting, one column per chosen frame

    mask_rows: a list of boolean arrays of shape (T, height, width); sizes may differ between rows
    frame_numbers: the frame numbers written above the columns; by default frame_indices + 1
    """
    if frame_numbers is None:
        frame_numbers = [index + 1 for index in frame_indices]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    number_of_rows = len(mask_rows)
    number_of_columns = len(frame_indices)
    figure, axes = plt.subplots(number_of_rows, number_of_columns, figsize=(2.4 * number_of_columns, 1.5 * number_of_rows), squeeze=False)
    cells = itertools.product(range(number_of_rows), range(number_of_columns))
    for row, column in cells:
        axis = axes[row, column]
        axis.imshow(mask_rows[row][frame_indices[column]], cmap="gray", vmin=0, vmax=1)
        axis.set_xticks([])
        axis.set_yticks([])
        if column == 0:
            axis.set_ylabel(row_titles[row], rotation=0, ha="right", va="center", fontsize=8)
        if row == 0:
            axis.set_title(f"frame {frame_numbers[column]}", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_f1_scores(scores: dict, title: str, output_path: Path) -> None:
    """F1 score of each method: one gray dot per annotated frame and a black bar for the mean

    scores: {method name: array of F1 scores, one per annotated frame}
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    method_names = list(scores)
    figure, axis = plt.subplots(figsize=(1.1 * len(method_names) + 2, 3.5))
    for position, method_name in enumerate(method_names):
        values = scores[method_name]
        axis.bar(position, values.mean(), width=0.6, color="lightgray", edgecolor="black")
        axis.scatter(np.full(len(values), position), values, color="black", s=10, zorder=3)
    axis.set_xticks(range(len(method_names)))
    axis.set_xticklabels(method_names, rotation=30, ha="right", fontsize=8)
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1 score")
    axis.set_title(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_brightness_gains(gains: dict, output_path: Path) -> None:
    """Gain of each frame for the lighting stress test (1 = original brightness)

    gains: {name of the change: array of T gains}
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 2.8))
    line_styles = ["-", "--", ":"]
    for position, change_name in enumerate(gains):
        frame_numbers = np.arange(1, len(gains[change_name]) + 1)
        axis.plot(frame_numbers, gains[change_name], color="black", linestyle=line_styles[position], label=change_name)
    axis.set_xlabel("frame")
    axis.set_ylabel("brightness gain")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_mean_f1_by_condition(mean_scores: dict, output_path: Path) -> None:
    """Grouped bars: mean F1 of each method (one bar per method) for each condition (one group per condition)

    mean_scores: {condition name: {method name: mean F1}}, the same methods in every condition
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    condition_names = list(mean_scores)
    method_names = list(mean_scores[condition_names[0]])
    bar_width = 0.8 / len(method_names)
    gray_levels = np.linspace(0.15, 0.85, len(method_names))
    figure, axis = plt.subplots(figsize=(1.6 * len(condition_names) + 2, 3.5))
    for position, method_name in enumerate(method_names):
        values = [mean_scores[condition][method_name] for condition in condition_names]
        offsets = np.arange(len(condition_names)) + position * bar_width
        axis.bar(offsets, values, width=bar_width, color=str(gray_levels[position]), edgecolor="black", label=method_name)
    axis.set_xticks(np.arange(len(condition_names)) + 0.4 - bar_width / 2)
    axis.set_xticklabels(condition_names, fontsize=8)
    axis.set_ylim(0, 1)
    axis.set_ylabel("mean F1 score")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_pixel_score(result: dict, chance_level: float, drops: list, frames_per_second: int, output_path: Path) -> None:
    """Pixel IoU of each aligned frame over time, with the chance level and the biggest drops

    result: output of similarity.similarity_score; drops: list of (reference frame number, score)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 3))
    times = result["frame_numbers"] / frames_per_second
    axis.plot(times, result["scores"], color="black", linewidth=1, label="IoU per frame")
    axis.axhline(chance_level, color="gray", linestyle="--", label="chance level (95th percentile)")
    for frame_number, _ in drops:
        axis.axvline(frame_number / frames_per_second, color="gray", linestyle=":")
    axis.set_xlabel("time in the reference window (seconds)")
    axis.set_ylabel("IoU of the silhouettes")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_offset_search(pixel_results: dict, rhythm_result: dict, output_path: Path) -> None:
    """Left: mean IoU for each offset (as filmed and mirrored); right: rhythm correlation for each offset

    Each panel shows its chance level as a dashed line
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(9, 3))
    for line_style, name in zip(["-", "--"], ["as filmed", "mirrored"]):
        result = pixel_results[name]
        left_axis.plot(result["offsets_tried"], result["mean_by_offset"], color="black", linestyle=line_style, label=name)
    left_axis.axhline(pixel_results["chance level"], color="gray", linestyle=":", label="chance level")
    left_axis.set_xlabel("offset (frames)")
    left_axis.set_ylabel("mean IoU")
    left_axis.legend(fontsize=8)
    right_axis.plot(rhythm_result["offsets_tried"], rhythm_result["correlation_by_offset"], color="black")
    right_axis.axhline(rhythm_result["chance level"], color="gray", linestyle=":", label="chance level")
    right_axis.set_xlabel("offset (frames)")
    right_axis.set_ylabel("rhythm correlation")
    right_axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def draw_motion_curves(axis: plt.Axes, rhythm_result: dict, frames_per_second: int) -> None:
    """Draw the two aligned motion curves, each standardised (mean 0, spread 1) so their shapes can be compared"""
    times = rhythm_result["frame_numbers"] / frames_per_second
    for color, name in zip(["black", "gray"], ["reference", "learner"]):
        curve = rhythm_result[f"{name}_part"]
        axis.plot(times, (curve - curve.mean()) / curve.std(), color=color, linewidth=1, label=name)
    axis.set_ylabel("movement (standardised)")
    axis.legend(fontsize=8)


def draw_local_correlation(axis: plt.Axes, rhythm_result: dict, frames_per_second: int) -> None:
    """Draw the correlation over a sliding window, with the moments where the rhythm is lost as dotted lines"""
    axis.plot(rhythm_result["local_frame_numbers"] / frames_per_second, rhythm_result["local"], color="black")
    axis.axhline(0, color="gray", linewidth=0.5)
    for frame_number, _ in rhythm_result["lost_moments"]:
        axis.axvline(frame_number / frames_per_second, color="gray", linestyle=":")
    axis.set_ylim(-1, 1)
    axis.set_ylabel("correlation over 2 s")


def plot_rhythm(rhythm_result: dict, frames_per_second: int, output_path: Path) -> None:
    """Top: the two aligned motion curves (standardised); bottom: the correlation over a sliding window"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, (top_axis, bottom_axis) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    draw_motion_curves(top_axis, rhythm_result, frames_per_second)
    draw_local_correlation(bottom_axis, rhythm_result, frames_per_second)
    bottom_axis.set_xlabel("time in the reference window (seconds)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_motion_curves(rhythm_result: dict, frames_per_second: int, output_path: Path) -> None:
    """The two aligned motion curves alone (the top half of plot_rhythm)"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 2.8))
    draw_motion_curves(axis, rhythm_result, frames_per_second)
    axis.set_xlabel("time in the reference window (seconds)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_local_correlation(rhythm_result: dict, frames_per_second: int, output_path: Path) -> None:
    """The correlation over a sliding window alone, with the lost moments (the bottom half of plot_rhythm)"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 2.8))
    draw_local_correlation(axis, rhythm_result, frames_per_second)
    axis.set_xlabel("time in the reference window (seconds)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_score_by_offset(rhythm_result: dict, marked_offsets: dict, frames_per_second: int, output_path: Path) -> None:
    """Rhythm score for each time offset (in seconds), with some offsets marked by vertical lines

    marked_offsets: {label: offset in frames}, for example {"by ear": 0, "from the music": 5}
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 3))
    offsets_seconds = np.array(rhythm_result["offsets_tried"]) / frames_per_second
    axis.plot(offsets_seconds, rhythm_result["correlation_by_offset"], color="black")
    line_styles = ["--", ":"]
    for line_style, (label, offset) in zip(line_styles, marked_offsets.items()):
        axis.axvline(offset / frames_per_second, color="gray", linestyle=line_style, label=label)
    axis.set_xlabel("time offset of the learner (seconds)")
    axis.set_ylabel("rhythm score")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def show_figure(image_path: Path) -> None:
    """Show a saved PNG or GIF inside the notebook (our plot functions save files and never open a window)"""
    # Imported here, not at the top, so that main.py does not need IPython
    from IPython.display import Image as IPythonImage
    from IPython.display import display
    display(IPythonImage(filename=str(image_path)))


def plot_small_matrices(matrices: list[np.ndarray], titles: list[str], output_path: Path) -> None:
    """Draw small matrices side by side as gray images, with each value written in its cell

    Used for the toy example: rows are pixels, columns are frames
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    number_of_matrices = len(matrices)
    figure, axes = plt.subplots(1, number_of_matrices, figsize=(2.2 * number_of_matrices, 3), squeeze=False)
    for axis, matrix, title in zip(axes[0], matrices, titles):
        axis.imshow(matrix, cmap="gray", vmin=-0.2, vmax=1.0)
        write_cell_values(axis, matrix)
        axis.set_xticks(range(matrix.shape[1]), [f"frame {index + 1}" for index in range(matrix.shape[1])], fontsize=7)
        axis.set_yticks(range(matrix.shape[0]), [f"pixel {index + 1}" for index in range(matrix.shape[0])], fontsize=7)
        axis.set_title(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def write_cell_values(axis: plt.Axes, matrix: np.ndarray) -> None:
    """Write the value of each cell (2 decimals) on an image of a small matrix"""
    # One loop over all (row, column) pairs, built first
    cells = itertools.product(range(matrix.shape[0]), range(matrix.shape[1]))
    for row, column in cells:
        value = matrix[row, column]
        # Dark text on light cells, light text on dark cells
        text_color = "black" if value > 0.4 else "white"
        axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color=text_color)
