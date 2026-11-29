"""Compute or read everything the notebook shows, from the videos of config.py

main.py calls write_notebook_data, which computes everything and writes notebook_data/
The notebook calls the *_data functions: with recompute it computes, otherwise it reads notebook_data/
Each Robust PCA run is saved in results/decompositions/ and loaded the next time instead of being run again
Every function takes `settings`, the config module, so all the parameters come from config.py
"""

import json
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np

from rpca_dance.evaluation import (
    apply_brightness, baseline_masks, foreground_masks, keep_region, lighting_gains, load_ground_truth, mean_f1,
)
from rpca_dance.plots import save_frame_image, save_gif, side_by_side, upscale_video
from rpca_dance.rhythm import (
    amplitude_envelope, find_offset, find_rhythm_offset, iou_chance_level, motion_curve, overlapping_frames,
    paired_silhouettes, passage_selection, rhythm_chance_level, rhythm_score, selected_chance_level, selected_correlation,
)
from rpca_dance.rpca import choose_weights, rpca_fista
from rpca_dance.simulation import load_results, run_simulation_grid, save_results
from rpca_dance.video import (
    camera_drift, download_audio, frames_to_matrix, load_audio_window, matrix_to_frames, prepare_video, video_id,
)

# Frames shown in the lambda figure (0-based): frames 45, 134, 267 and 356
SHOWN_FRAMES = [44, 133, 266, 355]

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


# ---------------------------------------------------------------- videos and Robust PCA runs

def run_name(url: str, start_seconds: float, duration_seconds: float) -> str:
    """Name of the saved runs of one video window, for example gSm-eTRl9JE_24s_50s"""
    return f"{video_id(url)}_{start_seconds:g}s_{duration_seconds:g}s"


def reference_frames(settings: ModuleType) -> np.ndarray:
    """Frames of the reference window at 160 x 90"""
    return prepare_video(settings.REFERENCE_VIDEO_URL, settings.FRAMES_DIR / video_id(settings.REFERENCE_VIDEO_URL),
                         settings.RAW_VIDEO_DIR, settings.START_SECONDS, settings.DURATION_SECONDS,
                         settings.FRAMES_PER_SECOND, settings.FRAME_WIDTH, settings.FRAME_HEIGHT)


def reference_name(settings: ModuleType) -> str:
    """Name of the saved runs of the reference window"""
    return run_name(settings.REFERENCE_VIDEO_URL, settings.START_SECONDS, settings.DURATION_SECONDS)


def saved_run(
    matrix: np.ndarray, low_rank_weight: float, sparse_weight: float, noise_level: float,
    file_name: str, settings: ModuleType,
) -> dict:
    """Robust PCA (FISTA) with given lambdas: loaded from results/decompositions/<file_name>.npz if saved,
    run and saved otherwise (L and S as float32, to halve the file size)

    Output: {"low_rank", "sparse", "low_rank_weight", "sparse_weight", "noise_level", "rank"}
    """
    output_path = settings.DECOMPOSITIONS_DIR / f"{file_name}.npz"
    if output_path.exists():
        print(f"Loading saved Robust PCA run: {output_path.name}")
        saved = np.load(output_path)
        return {key: saved[key] for key in ["low_rank", "sparse", "low_rank_weight", "sparse_weight", "noise_level", "rank"]}
    print(f"Running Robust PCA: lambda1 = {low_rank_weight:.4f}, lambda2 = {sparse_weight:.5f}")
    low_rank, sparse, history = rpca_fista(matrix, low_rank_weight, sparse_weight, settings.FISTA_TOLERANCE,
                                           settings.RPCA_MAX_ITERATIONS, verbose=True)
    result = {"low_rank": low_rank.astype(np.float32), "sparse": sparse.astype(np.float32),
              "low_rank_weight": low_rank_weight, "sparse_weight": sparse_weight, "noise_level": noise_level,
              "rank": history["rank"][-1]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    return result


def video_run(frames: np.ndarray, name: str, rule: str, settings: ModuleType) -> tuple[dict, np.ndarray]:
    """Robust PCA on a video with one lambda rule (see saved_run), and its dancer masks |S| > threshold"""
    matrix = frames_to_matrix(frames)
    low_rank_weight, sparse_weight, noise_level = choose_weights(matrix, rule)
    result = saved_run(matrix, low_rank_weight, sparse_weight, noise_level, f"{name}_{rule}", settings)
    masks = foreground_masks(result["sparse"], settings.FRAME_HEIGHT, settings.FRAME_WIDTH, settings.MASK_THRESHOLD)
    print(f"Robust PCA, {rule} rule: rank of L {int(result['rank'])}, dancer share {masks.mean():.4f}")
    return result, masks


def learner_masks(settings: ModuleType) -> np.ndarray:
    """Masks of the learner video (main lambda rule), set to False outside its region of interest"""
    learner = settings.LEARNER_VIDEO
    frames = prepare_video(learner["url"], settings.FRAMES_DIR / video_id(learner["url"]), settings.RAW_VIDEO_DIR,
                           learner["start_seconds"], learner["duration_seconds"], settings.FRAMES_PER_SECOND,
                           settings.FRAME_WIDTH, settings.FRAME_HEIGHT)
    name = run_name(learner["url"], learner["start_seconds"], learner["duration_seconds"])
    _, masks = video_run(frames, name, settings.MAIN_LAMBDA_RULE, settings)
    return keep_region(masks, learner["region_of_interest"])


# ---------------------------------------------------------------- part B: lambda rules, F1, lighting test

def lit_run_masks(lit_matrix: np.ndarray, change_name: str, main_result: dict, settings: ModuleType) -> dict:
    """Masks of the three methods on the reference matrix with a light change: {method name: masks}

    Robust PCA keeps the lambdas of the original video (main_result): the dancers and the noise do not change,
    only the lighting does
    """
    file_name = f"{reference_name(settings)}_lighting_{change_name.replace(' ', '_')}"
    result = saved_run(lit_matrix, main_result["low_rank_weight"], main_result["sparse_weight"],
                       main_result["noise_level"], file_name, settings)
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    masks = {"Robust PCA": foreground_masks(result["sparse"], height, width, settings.MASK_THRESHOLD)}
    masks.update(baseline_masks(lit_matrix, height, width, settings.MASK_THRESHOLD, settings.CLASSIC_PCA_RANK))
    return masks


def lighting_f1(frames: np.ndarray, main_masks: np.ndarray, main_result: dict, settings: ModuleType) -> dict:
    """Mean F1 of the three methods on the original video and under each light change: {condition: {method: mean F1}}

    The hand-made masks only exist for the default reference video
    """
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    matrix = frames_to_matrix(frames)
    truth = load_ground_truth(settings.GROUND_TRUTH_DIR, height, width)
    original = {"Robust PCA": main_masks}
    original.update(baseline_masks(matrix, height, width, settings.MASK_THRESHOLD, settings.CLASSIC_PCA_RANK))
    scores = {"original": mean_f1(original, truth)}
    gains = lighting_gains(matrix.shape[1], settings.LIGHTING_RAMP_AMPLITUDE, settings.LIGHTING_STEP_FRAMES,
                           settings.LIGHTING_STEP_GAIN)
    for change_name, change_gains in gains.items():
        print(f"Lighting test: {change_name}")
        masks = lit_run_masks(apply_brightness(matrix, change_gains), change_name, main_result, settings)
        scores[change_name] = mean_f1(masks, truth)
    return scores


def run_numbers(result: dict) -> dict:
    """The numbers of one Robust PCA run that the notebook prints: sigma, lambda1, lambda2 and the rank of L"""
    return {"noise_level": float(result["noise_level"]), "low_rank_weight": float(result["low_rank_weight"]),
            "sparse_weight": float(result["sparse_weight"]), "rank": int(result["rank"])}


def compute_part_b(settings: ModuleType) -> dict:
    """Part B from the video: camera drift, one run per lambda rule, the masks of the shown frames, mean F1 with and
    without the light changes

    Output: {"largest_drift", "runs" (by rule), "lighting_f1", "shown_frame_numbers", "shown_frames", "shown_masks" (by rule)}
    """
    frames = reference_frames(settings)
    drift = camera_drift(frames, settings.DRIFT_BLOCK_FRAMES)
    results = {}
    masks = {}
    for rule in settings.LAMBDA_RULES:
        results[rule], masks[rule] = video_run(frames, reference_name(settings), rule, settings)
    main_rule = settings.MAIN_LAMBDA_RULE
    return {
        "largest_drift": float(np.hypot(drift[:, 0], drift[:, 1]).max()),
        "runs": {rule: run_numbers(results[rule]) for rule in results},
        "lighting_f1": lighting_f1(frames, masks[main_rule], results[main_rule], settings),
        "shown_frame_numbers": [index + 1 for index in SHOWN_FRAMES],
        "shown_frames": frames[SHOWN_FRAMES],
        "shown_masks": {rule: masks[rule][SHOWN_FRAMES] for rule in masks},
    }


# ---------------------------------------------------------------- part C: music offset, pixel score, rhythm score

def window_envelope(url: str, start_seconds: float, duration_seconds: float, settings: ModuleType) -> np.ndarray:
    """How loud the sound of one video window is over time (the sound is downloaded if it is not on disk yet)"""
    audio_path = download_audio(url, settings.RAW_VIDEO_DIR)
    samples = load_audio_window(audio_path, start_seconds, duration_seconds, settings.AUDIO_SAMPLE_RATE)
    return amplitude_envelope(samples, settings.AUDIO_SAMPLE_RATE, settings.AUDIO_ENVELOPE_RATE)


def music_offset(settings: ModuleType) -> dict:
    """Offset between the reference window and the learner window, from the music: the shift of the learner's
    loudness curve that best matches the reference one, within +-2 s

    Output: {"seconds", "frames"} (the offset in video frames, rounded)
    """
    learner = settings.LEARNER_VIDEO
    reference_envelope = window_envelope(settings.REFERENCE_VIDEO_URL, settings.START_SECONDS, settings.DURATION_SECONDS,
                                         settings)
    learner_envelope = window_envelope(learner["url"], learner["start_seconds"], learner["duration_seconds"], settings)
    lag, _, _ = find_rhythm_offset(reference_envelope, learner_envelope, 0, settings.AUDIO_MAX_LAG_VALUES,
                                   settings.AUDIO_MIN_OVERLAP_VALUES)
    seconds = lag / settings.AUDIO_ENVELOPE_RATE
    frames = int(round(lag * settings.FRAMES_PER_SECOND / settings.AUDIO_ENVELOPE_RATE))
    print(f"Offset from the music: {seconds:+.2f} s ({frames:+d} frames)")
    return {"seconds": seconds, "frames": frames}


def search_scores(reference_masks: np.ndarray, learner_masks: np.ndarray, settings: ModuleType) -> dict:
    """Pixel score with its chance level, and the rhythm score for every offset within +-5 s of the start offset

    Output: {"pixel": {"score", "chance level"}, "search": {"offset", "offsets_tried", "correlation_by_offset"}}
    """
    start, shift, overlap = settings.LEARNER_START_OFFSET_FRAMES, settings.MAX_OFFSET_FRAMES, settings.MIN_OVERLAP_FRAMES
    reference_silhouettes, learner_silhouettes = paired_silhouettes(
        reference_masks, learner_masks, start, shift, settings.SILHOUETTE_OUTLIER_SHARE,
        settings.SILHOUETTE_WIDTH, settings.SILHOUETTE_HEIGHT,
    )
    # The pixel score is the best mean IoU over the offsets
    _, _, mean_by_offset = find_offset(reference_silhouettes, learner_silhouettes, start, shift, overlap)
    chance = iou_chance_level(reference_silhouettes, learner_silhouettes, start, shift, overlap,
                              settings.PIXEL_CHANCE_REPEATS, settings.RANDOM_SEED, settings.CHANCE_PERCENTILE)
    reference_curve = motion_curve(reference_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    learner_curve = motion_curve(learner_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    rhythm = rhythm_score(reference_curve, learner_curve, start, shift, overlap, settings.RHYTHM_LOCAL_WINDOW_FRAMES,
                          settings.NUMBER_OF_DROPS)
    return {
        "pixel": {"score": float(mean_by_offset.max()), "chance level": chance},
        "search": {"offset": rhythm["offset"], "offsets_tried": rhythm["offsets_tried"],
                   "correlation_by_offset": rhythm["correlation_by_offset"]},
    }


def known_offset_scores(reference_masks: np.ndarray, learner_masks: np.ndarray, offset: int, settings: ModuleType) -> dict:
    """Rhythm score at a known offset (no search), on the whole clip and on the unison passages, with chance levels

    Without a search, the chance level takes no maximum: it is the percentile of the correlations at the circular shifts
    Output: {"rhythm": rhythm_score result plus "chance level", "unison": {"score", "chance level"},
    "reference_silhouettes", "learner_silhouettes"}
    """
    reference_silhouettes, learner_silhouettes = paired_silhouettes(
        reference_masks, learner_masks, offset, 0, settings.SILHOUETTE_OUTLIER_SHARE,
        settings.SILHOUETTE_WIDTH, settings.SILHOUETTE_HEIGHT,
    )
    reference_curve = motion_curve(reference_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    learner_curve = motion_curve(learner_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    min_shift, percentile = settings.RHYTHM_MIN_CIRCULAR_SHIFT_FRAMES, settings.CHANCE_PERCENTILE
    rhythm = rhythm_score(reference_curve, learner_curve, offset, 0, settings.MIN_OVERLAP_FRAMES,
                          settings.RHYTHM_LOCAL_WINDOW_FRAMES, settings.NUMBER_OF_DROPS)
    rhythm["chance level"] = rhythm_chance_level(reference_curve, learner_curve, offset, 0, settings.MIN_OVERLAP_FRAMES,
                                                 min_shift, percentile)
    unison = passage_selection(len(reference_curve) + 1, settings.UNISON_PASSAGES_SECONDS, settings.START_SECONDS,
                               settings.FRAMES_PER_SECOND)
    return {
        "rhythm": rhythm,
        "unison": {"score": selected_correlation(reference_curve, learner_curve, offset, unison),
                   "chance level": selected_chance_level(reference_curve, learner_curve, offset, unison, min_shift, percentile)},
        "reference_silhouettes": reference_silhouettes,
        "learner_silhouettes": learner_silhouettes,
    }


def compute_part_c(settings: ModuleType) -> dict:
    """Part C from the videos: the learner against the reference, at the music offset and for every offset

    Output: {"offset", "pixel", "search" (rhythm score by offset), "rhythm" (at the music offset), "unison"}
    """
    _, reference_masks = video_run(reference_frames(settings), reference_name(settings), settings.MAIN_LAMBDA_RULE, settings)
    masks = learner_masks(settings)
    offset = music_offset(settings)
    known = known_offset_scores(reference_masks, masks, offset["frames"], settings)
    searched = search_scores(reference_masks, masks, settings)
    return {
        "offset": offset,
        "pixel": searched["pixel"],
        "search": searched["search"],
        "rhythm": {key: known["rhythm"][key] for key in RHYTHM_KEYS},
        "unison": known["unison"],
    }


# ---------------------------------------------------------------- the three GIFs

def decomposition_video(settings: ModuleType) -> np.ndarray:
    """A few seconds of the reference video, its background L and its dancers |S|, side by side"""
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    frames = reference_frames(settings)
    result, _ = video_run(frames, reference_name(settings), settings.MAIN_LAMBDA_RULE, settings)
    shown = slice(settings.DECOMPOSITION_GIF_START_FRAME, settings.DECOMPOSITION_GIF_START_FRAME + settings.GIF_FRAMES)
    background = matrix_to_frames(result["low_rank"], height, width)[shown]
    dancers = np.abs(matrix_to_frames(result["sparse"], height, width)[shown]) * settings.GIF_DANCER_GAIN
    return side_by_side([frames[shown], background, dancers])


def lighting_video(settings: ModuleType) -> np.ndarray:
    """Around the sudden drop of light at frame 100: the video with the drop, the median's masks and Robust PCA's masks"""
    frames = reference_frames(settings)
    main_result, _ = video_run(frames, reference_name(settings), settings.MAIN_LAMBDA_RULE, settings)
    matrix = frames_to_matrix(frames)
    change_name = f"step at {settings.LIGHTING_STEP_FRAMES[0]}"
    gains = lighting_gains(matrix.shape[1], settings.LIGHTING_RAMP_AMPLITUDE, settings.LIGHTING_STEP_FRAMES,
                           settings.LIGHTING_STEP_GAIN)[change_name]
    lit_matrix = apply_brightness(matrix, gains)
    masks = lit_run_masks(lit_matrix, change_name, main_result, settings)
    shown = slice(settings.LIGHTING_GIF_START_FRAME, settings.LIGHTING_GIF_START_FRAME + settings.GIF_FRAMES)
    lit_frames = matrix_to_frames(lit_matrix, settings.FRAME_HEIGHT, settings.FRAME_WIDTH)
    return side_by_side([lit_frames[shown], masks["temporal median"][shown], masks["Robust PCA"][shown]])


def learner_video(settings: ModuleType) -> np.ndarray:
    """A few seconds of the reference and learner silhouettes, paired at the offset from the music"""
    _, reference_masks = video_run(reference_frames(settings), reference_name(settings), settings.MAIN_LAMBDA_RULE, settings)
    offset = music_offset(settings)["frames"]
    scores = known_offset_scores(reference_masks, learner_masks(settings), offset, settings)
    reference_pairs, learner_pairs, reference_numbers = overlapping_frames(
        scores["reference_silhouettes"], scores["learner_silhouettes"], offset,
    )
    first = settings.LEARNER_GIF_START_FRAME + 1  # frame numbers count from 1
    shown = (reference_numbers >= first) & (reference_numbers < first + settings.GIF_FRAMES)
    pairs = side_by_side([reference_pairs[shown], learner_pairs[shown]])
    return upscale_video(pairs, settings.SILHOUETTE_GIF_UPSCALE)


# The three GIFs of the notebook, and the function that builds each one
GIF_BUILDERS = {"decomposition.gif": decomposition_video, "lighting.gif": lighting_video, "learner.gif": learner_video}


# ---------------------------------------------------------------- notebook_data/ and the notebook's loaders

def to_plain_python(value):
    """Turn a numpy array or number into a list or a Python number, so json can write it"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item()


def write_json(data: dict, output_path: Path) -> None:
    """Save a dictionary of numbers, lists and numpy values as a JSON file"""
    output_path.write_text(json.dumps(data, indent=1, default=to_plain_python))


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
    part_b = json.loads((data_dir / "part_b.json").read_text())
    images = np.load(data_dir / "part_b_frames.npz")
    part_b["shown_frames"] = images["shown_frames"]
    part_b["shown_masks"] = {}
    for rule in part_b["runs"]:
        part_b["shown_masks"][rule] = images[f"masks_{rule}"]
    return part_b


def read_part_c(data_dir: Path) -> dict:
    """Part C from notebook_data/, in the same form as compute_part_c"""
    part_c = json.loads((data_dir / "part_c.json").read_text())
    for group, key in PART_C_CURVES:
        part_c[group][key] = np.array(part_c[group][key])
    return part_c


def sample_frame(settings: ModuleType, recompute: bool) -> Path:
    """Path of the first frame of the reference window, 4 times larger"""
    if recompute:
        image_path = settings.RESULTS_DIR / "notebook" / "sample_frame.png"
        save_frame_image(reference_frames(settings)[0], image_path, upscale_factor=4)
        return image_path
    return settings.NOTEBOOK_DATA_DIR / "sample_frame.png"


def simulation_data(settings: ModuleType, recompute: bool) -> dict:
    """Results of the simulation grid (phase transition diagram)

    With recompute, the grid is loaded from results/simulation_results.npz if saved, run and saved otherwise (about 5 minutes)
    """
    if not recompute:
        return load_results(settings.NOTEBOOK_DATA_DIR / "simulation_results.npz")
    grid_path = settings.RESULTS_DIR / "simulation_results.npz"
    if grid_path.exists():
        return load_results(grid_path)
    results = run_simulation_grid(settings.SIMULATION_SIZE, settings.SIMULATION_RANK_RATIOS, settings.SIMULATION_SPARSITIES,
                                  settings.SIMULATION_TRIALS, settings.SIMULATION_LOW_RANK_WEIGHT,
                                  settings.FISTA_TOLERANCE, settings.RPCA_MAX_ITERATIONS, settings.RANDOM_SEED)
    save_results(results, grid_path)
    return results


def part_b_data(settings: ModuleType, recompute: bool) -> dict:
    """Everything Part B of the notebook shows"""
    if recompute:
        return compute_part_b(settings)
    return read_part_b(settings.NOTEBOOK_DATA_DIR)


def part_c_data(settings: ModuleType, recompute: bool) -> dict:
    """Everything Part C of the notebook shows"""
    if recompute:
        return compute_part_c(settings)
    return read_part_c(settings.NOTEBOOK_DATA_DIR)


def gif_path(name: str, settings: ModuleType, recompute: bool) -> Path:
    """Path of one GIF of the notebook: rebuilt from the runs into results/notebook/, or the saved one in notebook_data/"""
    if recompute:
        output_path = settings.RESULTS_DIR / "notebook" / name
        save_gif(GIF_BUILDERS[name](settings), settings.FRAMES_PER_SECOND, output_path)
        return output_path
    return settings.NOTEBOOK_DATA_DIR / name


def score_at_offset(search: dict, offset: int) -> float:
    """Rhythm score of the offset search at one given offset (in frames)"""
    position = list(search["offsets_tried"]).index(offset)
    return float(search["correlation_by_offset"][position])


def write_notebook_data(settings: ModuleType) -> None:
    """Compute everything the notebook shows (Robust PCA runs loaded from results/ if saved) and write notebook_data/"""
    data_dir = settings.NOTEBOOK_DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    print("Part A: sample frame and simulation grid")
    shutil.copy(sample_frame(settings, True), data_dir / "sample_frame.png")
    save_results(simulation_data(settings, True), data_dir / "simulation_results.npz")
    print("Part B: the reference video")
    save_part_b(part_b_data(settings, True), data_dir)
    print("Part C: the learner video")
    write_json(part_c_data(settings, True), data_dir / "part_c.json")
    print("The three GIFs")
    for name in GIF_BUILDERS:
        shutil.copy(gif_path(name, settings, True), data_dir / name)
