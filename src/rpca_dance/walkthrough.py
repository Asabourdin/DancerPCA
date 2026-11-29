"""The data of the notebook: recomputed from the videos, or read from the small files of notebook_data/

compute_*: the same steps as main.py (each Robust PCA run is loaded from results/ if saved, run and saved otherwise)
read_*: only notebook_data/, which main.py writes at the end of each run on the reference video
Each *_data function has one branch: if recompute, compute; otherwise read
"""

import json
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np

from rpca_dance.evaluation import evaluate_methods, load_ground_truth, mean_f1
from rpca_dance.experiments import lighting_gains, lighting_run_path, lighting_test_masks
from rpca_dance.lighting import apply_brightness
from rpca_dance.pipeline import (
    SHOWN_FRAMES, audio_offset_check, known_offset_scores, largest_drift, learner_masks, learner_settings,
    lighting_masks_by_condition, reference_frames, sample_frame_image, search_scores, simulation_grid, video_run,
)
from rpca_dance.plots import save_montage_gif, side_by_side, upscale_video
from rpca_dance.similarity import overlapping_frames
from rpca_dance.simulation import load_results, save_results
from rpca_dance.video import frames_to_matrix, matrix_to_frames

# What part C keeps of the rhythm score at the music offset
RHYTHM_KEYS = [
    "score", "chance level", "lost_moments", "frame_numbers", "reference_part", "learner_part", "local", "local_frame_numbers",
]

# Curves of part C that are saved as lists in JSON and turned back into arrays when read
PART_C_CURVES = [
    ("search", "offsets_tried"), ("search", "correlation_by_offset"),
    ("rhythm", "frame_numbers"), ("rhythm", "reference_part"), ("rhythm", "learner_part"),
    ("rhythm", "local"), ("rhythm", "local_frame_numbers"),
]


def to_plain_python(value):
    """Turn a numpy array or number into a list or a Python number, so json can write it"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item()


def write_json(data: dict, output_path: Path) -> None:
    """Save a dictionary of numbers, lists and numpy values as a JSON file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=1, default=to_plain_python))


def read_json(input_path: Path) -> dict:
    """Read a JSON file of notebook_data/, with a clear message if it is missing"""
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}: run python main.py, or set RECOMPUTE = True in the notebook.")
    return json.loads(input_path.read_text())


def sample_frame(settings: ModuleType, recompute: bool) -> Path:
    """Path of the first frame of the reference window, 4 times larger"""
    if recompute:
        return sample_frame_image(settings)
    return settings.NOTEBOOK_DATA_DIR / "sample_frame.png"


def simulation_data(settings: ModuleType, recompute: bool) -> dict:
    """Results of the simulation grid (phase transition diagram)"""
    if recompute:
        return simulation_grid(settings)
    return load_results(settings.NOTEBOOK_DATA_DIR / "simulation_results.npz")


def run_numbers(result: dict) -> dict:
    """The numbers of one Robust PCA run that the notebook prints: sigma, lambda1, lambda2 and the rank of L"""
    return {"noise_level": float(result["noise_level"]), "low_rank_weight": float(result["low_rank_weight"]),
            "sparse_weight": float(result["sparse_weight"]), "rank": int(result["rank"])}


def runs_by_rule(frames: np.ndarray, settings: ModuleType) -> tuple[dict, dict]:
    """One Robust PCA run per lambda rule on the reference video: {rule: run result} and {rule: masks}"""
    results = {}
    masks = {}
    for rule in settings.LAMBDA_RULES:
        results[rule], masks[rule] = video_run(frames, settings.REFERENCE_VIDEO_URL, rule, settings)
    return results, masks


def lighting_f1(frames: np.ndarray, rpca_masks: np.ndarray, rpca_result: dict, settings: ModuleType) -> dict:
    """Mean F1 of the three methods on the original video and under each light change: {condition: {method: mean F1}}"""
    by_condition, _ = lighting_masks_by_condition(frames, rpca_masks, rpca_result, settings)
    truth = load_ground_truth(settings.GROUND_TRUTH_DIR, settings.FRAME_HEIGHT, settings.FRAME_WIDTH)
    scores = {}
    for condition, condition_masks in by_condition.items():
        scores[condition] = mean_f1(evaluate_methods(condition_masks, truth))
    return scores


def compute_part_b(settings: ModuleType) -> dict:
    """Part B from the video: camera drift, one run per lambda rule, the masks of the shown frames, mean F1 with and
    without the light changes

    Output: {"largest_drift", "runs" and "shown_masks" (keyed by rule), "shown_frame_numbers", "shown_frames", "lighting_f1"}
    """
    frames = reference_frames(settings.REFERENCE_VIDEO_URL, settings)
    results, masks = runs_by_rule(frames, settings)
    main_rule = settings.MAIN_LAMBDA_RULE
    return {
        "largest_drift": largest_drift(frames, settings),
        "runs": {rule: run_numbers(results[rule]) for rule in results},
        "shown_frame_numbers": [index + 1 for index in SHOWN_FRAMES],
        "shown_frames": frames[SHOWN_FRAMES],
        "shown_masks": {rule: masks[rule][SHOWN_FRAMES] for rule in masks},
        "lighting_f1": lighting_f1(frames, masks[main_rule], results[main_rule], settings),
    }


def save_part_b(part_b: dict, data_dir: Path) -> None:
    """Numbers in part_b.json, the shown frames and masks in part_b_frames.npz"""
    numbers = {"largest_drift": part_b["largest_drift"], "runs": part_b["runs"], "lighting_f1": part_b["lighting_f1"],
               "shown_frame_numbers": part_b["shown_frame_numbers"]}
    write_json(numbers, data_dir / "part_b.json")
    images = {"shown_frames": part_b["shown_frames"].astype(np.float32)}
    for rule, masks in part_b["shown_masks"].items():
        images[f"masks_{rule}"] = masks
    np.savez_compressed(data_dir / "part_b_frames.npz", **images)


def read_part_b(data_dir: Path) -> dict:
    """Part B from notebook_data/, in the same form as compute_part_b"""
    part_b = read_json(data_dir / "part_b.json")
    images = np.load(data_dir / "part_b_frames.npz")
    part_b["shown_frames"] = images["shown_frames"]
    part_b["shown_masks"] = {}
    for rule in part_b["runs"]:
        part_b["shown_masks"][rule] = images[f"masks_{rule}"]
    return part_b


def part_b_data(settings: ModuleType, recompute: bool) -> dict:
    """Everything Part B of the notebook shows"""
    if recompute:
        return compute_part_b(settings)
    return read_part_b(settings.NOTEBOOK_DATA_DIR)


def compute_part_c(settings: ModuleType) -> dict:
    """Part C from the videos: the outdoor learner against the reference, at the music offset and for every offset

    Output: {"offset", "pixel", "search" (rhythm score by offset), "rhythm" (at the music offset), "unison"}
    """
    frames = reference_frames(settings.REFERENCE_VIDEO_URL, settings)
    _, reference_masks = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
    learner = learner_settings("outdoor", None, None, None, settings)
    learner_parts = learner_masks(learner, settings)
    offset = audio_offset_check(settings.REFERENCE_VIDEO_URL, learner, settings)
    known = known_offset_scores(reference_masks, learner_parts["masks"], offset["frames"], settings)
    search = search_scores(reference_masks, learner_parts["masks"], settings)
    return {
        "offset": {"seconds": offset["seconds"], "frames": offset["frames"]},
        "pixel": {"score": search["pixel"]["as filmed"]["mean_score"], "chance level": search["pixel"]["chance level"]},
        "search": {"offset": search["rhythm"]["offset"], "offsets_tried": search["rhythm"]["offsets_tried"],
                   "correlation_by_offset": search["rhythm"]["correlation_by_offset"]},
        "rhythm": {key: known["rhythm"][key] for key in RHYTHM_KEYS},
        "unison": {"score": known["unison"]["score"], "chance level": known["unison"]["chance level"]},
    }


def read_part_c(data_dir: Path) -> dict:
    """Part C from notebook_data/, in the same form as compute_part_c"""
    part_c = read_json(data_dir / "part_c.json")
    for group, key in PART_C_CURVES:
        part_c[group][key] = np.array(part_c[group][key])
    return part_c


def part_c_data(settings: ModuleType, recompute: bool) -> dict:
    """Everything Part C of the notebook shows"""
    if recompute:
        return compute_part_c(settings)
    return read_part_c(settings.NOTEBOOK_DATA_DIR)


def decomposition_video(settings: ModuleType) -> np.ndarray:
    """A few seconds of the reference video, its background L and its dancers |S|, side by side"""
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    frames = reference_frames(settings.REFERENCE_VIDEO_URL, settings)
    result, _ = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
    shown = slice(settings.DECOMPOSITION_GIF_START_FRAME, settings.DECOMPOSITION_GIF_START_FRAME + settings.GIF_FRAMES)
    background = matrix_to_frames(result["low_rank"], height, width)[shown]
    dancers = np.abs(matrix_to_frames(result["sparse"], height, width)[shown]) * settings.GIF_DANCER_GAIN
    return side_by_side([frames[shown], background, dancers])


def lighting_video(settings: ModuleType) -> np.ndarray:
    """Around the sudden drop of light at frame 100: the darkened video, the median's masks and Robust PCA's masks"""
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    frames = reference_frames(settings.REFERENCE_VIDEO_URL, settings)
    main_result, _ = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
    matrix = frames_to_matrix(frames)
    change_name = f"step at {settings.LIGHTING_STEP_FRAMES[0]}"
    gains = lighting_gains(matrix.shape[1], settings.LIGHTING_RAMP_AMPLITUDE, settings.LIGHTING_STEP_FRAMES,
                           settings.LIGHTING_STEP_GAIN)[change_name]
    lit_matrix = apply_brightness(matrix, gains)
    masks, _, _ = lighting_test_masks(
        lit_matrix, main_result, lighting_run_path(settings.DECOMPOSITIONS_DIR, change_name), settings.FISTA_TOLERANCE,
        settings.RPCA_MAX_ITERATIONS, height, width, settings.MASK_THRESHOLD, settings.CLASSIC_PCA_RANK,
    )
    shown = slice(settings.LIGHTING_GIF_START_FRAME, settings.LIGHTING_GIF_START_FRAME + settings.GIF_FRAMES)
    lit_frames = matrix_to_frames(lit_matrix, height, width)
    return side_by_side([lit_frames[shown], masks["temporal median"][shown], masks["Robust PCA"][shown]])


def learner_video(settings: ModuleType) -> np.ndarray:
    """A few seconds of the reference and outdoor learner silhouettes, paired at the offset from the music"""
    frames = reference_frames(settings.REFERENCE_VIDEO_URL, settings)
    _, reference_masks = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
    learner = learner_settings("outdoor", None, None, None, settings)
    learner_parts = learner_masks(learner, settings)
    offset = audio_offset_check(settings.REFERENCE_VIDEO_URL, learner, settings)["frames"]
    scores = known_offset_scores(reference_masks, learner_parts["masks"], offset, settings)
    reference_pairs, learner_pairs, reference_numbers = overlapping_frames(
        scores["reference_silhouettes"], scores["learner_silhouettes"], offset,
    )
    first = settings.LEARNER_GIF_START_FRAME + 1  # frame numbers count from 1
    shown = (reference_numbers >= first) & (reference_numbers < first + settings.GIF_FRAMES)
    pairs = side_by_side([reference_pairs[shown], learner_pairs[shown]])
    return upscale_video(pairs, settings.SILHOUETTE_GIF_UPSCALE)


# The three GIFs of the notebook, and the function that builds each one
GIF_BUILDERS = {"decomposition.gif": decomposition_video, "lighting.gif": lighting_video, "learner.gif": learner_video}


def gif_path(name: str, settings: ModuleType, recompute: bool) -> Path:
    """Path of one GIF of the notebook: rebuilt from the runs into results/notebook/, or the saved one in notebook_data/"""
    if recompute:
        output_path = settings.RESULTS_DIR / "notebook" / name
        save_montage_gif(GIF_BUILDERS[name](settings), settings.FRAMES_PER_SECOND, output_path)
        return output_path
    return settings.NOTEBOOK_DATA_DIR / name


def write_notebook_data(settings: ModuleType) -> None:
    """Compute everything the notebook shows (runs loaded from results/ if saved) and write it to notebook_data/"""
    data_dir = settings.NOTEBOOK_DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(sample_frame_image(settings), data_dir / "sample_frame.png")
    save_results(simulation_grid(settings), data_dir / "simulation_results.npz")
    save_part_b(compute_part_b(settings), data_dir)
    write_json(compute_part_c(settings), data_dir / "part_c.json")
    for name, build_video in GIF_BUILDERS.items():
        save_montage_gif(build_video(settings), settings.FRAMES_PER_SECOND, data_dir / name)
    print(f"Notebook data written to {data_dir}")


def score_at_offset(search: dict, offset: int) -> float:
    """Rhythm score of the offset search at one given offset (in frames)"""
    position = list(search["offsets_tried"]).index(offset)
    return float(search["correlation_by_offset"][position])
