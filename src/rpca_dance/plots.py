"""The figures and GIFs of the notebook"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def show_figure(image_path: Path) -> None:
    """Show a saved PNG or GIF inside the notebook (our plot functions save files and never open a window)"""
    # Imported here, not at the top, so that main.py does not need IPython
    from IPython.display import Image as IPythonImage
    from IPython.display import display
    display(IPythonImage(filename=str(image_path)))


def save_frame_image(frame: np.ndarray, output_path: Path, upscale_factor: int = 1) -> None:
    """Save one grayscale frame (values in [0, 1]) as a PNG file"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pixel_values = np.clip(frame, 0.0, 1.0) * 255
    image = Image.fromarray(pixel_values.astype(np.uint8))
    new_size = (image.width * upscale_factor, image.height * upscale_factor) #upscale_factor makes the image bigger so it is easier to look at
    image = image.resize(new_size, Image.Resampling.NEAREST)
    image.save(output_path)


def plot_small_matrices(matrices: list[np.ndarray], titles: list[str], output_path: Path) -> None:
    """Draw small matrices side by side as gray images, with each value written in its cell

    Used for the toy example: rows are pixels, columns are frames
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    number_of_matrices = len(matrices)
    figure, axes = plt.subplots(1, number_of_matrices, figsize=(2.2 * number_of_matrices, 3), squeeze=False)
    # All the matrices have the same shape, so the labels are built once
    frame_labels = [f"frame {index + 1}" for index in range(matrices[0].shape[1])]
    pixel_labels = [f"pixel {index + 1}" for index in range(matrices[0].shape[0])]
    for axis, matrix, title in zip(axes[0], matrices, titles):
        axis.imshow(matrix, cmap="gray", vmin=-0.2, vmax=1.0)
        write_cell_values(axis, matrix)
        axis.set_xticks(range(matrix.shape[1]), frame_labels, fontsize=7)
        axis.set_yticks(range(matrix.shape[0]), pixel_labels, fontsize=7)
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
    sparsity_labels = [f"{value:.2f}" for value in sparsities]
    rank_ratio_labels = [f"{value:.2f}" for value in rank_ratios]
    for axis, success_map, title in zip(axes[0], success_maps, titles):
        image = axis.imshow(success_map, origin="lower", cmap="gray", vmin=0, vmax=1)
        axis.set_xticks(range(len(sparsities)), sparsity_labels, rotation=90)
        axis.set_yticks(range(len(rank_ratios)), rank_ratio_labels)
        axis.set_xlabel("sparsity rho (share of corrupted entries)")
        axis.set_ylabel("rank ratio r / n")
        axis.set_title(title)
    figure.colorbar(image, ax=axes[0].tolist(), label="share of successful trials")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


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


def plot_mean_f1_by_condition(mean_scores: dict, output_path: Path) -> None:
    """Grouped bars: mean F1 of each method (one bar per method) for each condition (one group per condition)

    mean_scores: {condition name: {method name: mean F1}}, the same methods in every condition
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    condition_names = list(mean_scores)
    method_names = list(mean_scores[condition_names[0]])
    bar_width = 0.8 / len(method_names)
    gray_levels = np.linspace(0.15, 0.85, len(method_names))
    # One row per method, one column per condition
    all_values = np.array([list(mean_scores[condition].values()) for condition in condition_names]).T
    figure, axis = plt.subplots(figsize=(1.6 * len(condition_names) + 2, 3.5))
    for position, method_name in enumerate(method_names):
        values = all_values[position]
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


def plot_motion_curves(rhythm_result: dict, frames_per_second: int, output_path: Path) -> None:
    """The two aligned motion curves, each standardised (mean 0, spread 1) so their shapes can be compared"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 2.8))
    times = rhythm_result["frame_numbers"] / frames_per_second
    for color, name in zip(["black", "gray"], ["reference", "learner"]):
        curve = rhythm_result[f"{name}_part"]
        axis.plot(times, (curve - curve.mean()) / curve.std(), color=color, linewidth=1, label=name)
    axis.set_ylabel("movement (standardised)")
    axis.legend(fontsize=8)
    axis.set_xlabel("time in the reference window (seconds)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_local_correlation(rhythm_result: dict, frames_per_second: int, output_path: Path) -> None:
    """The correlation over a sliding window, with the moments where the rhythm is lost as dotted lines"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 2.8))
    axis.plot(rhythm_result["local_frame_numbers"] / frames_per_second, rhythm_result["local"], color="black")
    axis.axhline(0, color="gray", linewidth=0.5)
    for frame_number, _ in rhythm_result["lost_moments"]:
        axis.axvline(frame_number / frames_per_second, color="gray", linestyle=":")
    axis.set_ylim(-1, 1)
    axis.set_ylabel("correlation over 2 s")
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


def save_gif(montage_frames: np.ndarray, frames_per_second: int, output_path: Path) -> None:
    """Save a video (for example from side_by_side) as an animated GIF, at the speed of the sampled video"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for frame in montage_frames:
        pixel_values = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        images.append(Image.fromarray(pixel_values))
    duration_ms = int(1000 / frames_per_second)
    images[0].save(output_path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)
