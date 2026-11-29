"""Load or compute everything the notebook shows, from the video links of config.py

Used by main.py (which writes notebook_data/) and by the notebook (RECOMPUTE = True computes, False reads notebook_data/)
Each Robust PCA run is saved in results/decompositions/ and loaded the next time instead of being run again
Every function takes `settings`, the config module, so all the parameters come from config.py
"""

import json
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np

from rpca_dance.evaluation import (
    baseline_masks, evaluate_methods, foreground_masks, keep_region, load_ground_truth, mean_f1,
)
from rpca_dance.lighting import apply_brightness, lighting_gains
from rpca_dance.plots import save_frame_image, save_gif, side_by_side, upscale_video
from rpca_dance.rhythm import (
    amplitude_envelope, audio_offset_frames, audio_peak_check, comparison_silhouettes, envelope_offset, find_offset,
    iou_chance_level, overlapping_frames, passage_selection, rhythm_chance_level, rhythm_score,
    selected_chance_level, selected_correlation, smoothed_motion_curve,
)
from rpca_dance.rpca import choose_weights, rpca_fista
from rpca_dance.simulation import load_results, run_simulation_grid, save_results
from rpca_dance.video import (
    camera_drift, download_audio, frames_to_matrix, load_audio_window, matrix_to_frames, prepare_video, video_name,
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

def video_frames(source: str, start_seconds: float, duration_seconds: float, settings: ModuleType) -> np.ndarray:
    """Frames of one video window at 160 x 90 (downloaded and extracted only if they are not on disk yet)"""
    frames = prepare_video(source, settings.FRAMES_DIR / video_name(source), settings.RAW_VIDEO_DIR, start_seconds,
                           duration_seconds, settings.FRAMES_PER_SECOND, settings.FRAME_WIDTH, settings.FRAME_HEIGHT)
    print(f"Video {video_name(source)} ready: {frames.shape[0]} frames of {settings.FRAME_WIDTH} x {settings.FRAME_HEIGHT}")
    return frames


def reference_frames(settings: ModuleType) -> np.ndarray:
    """Frames of the reference window"""
    return video_frames(settings.REFERENCE_VIDEO_URL, settings.START_SECONDS, settings.DURATION_SECONDS, settings)


def run_path(source: str, run_label: str, settings: ModuleType) -> Path:
    """File of one saved Robust PCA run, for example results/decompositions/gSm-eTRl9JE_160x90_candes.npz"""
    size = f"{settings.FRAME_WIDTH}x{settings.FRAME_HEIGHT}"
    return settings.DECOMPOSITIONS_DIR / f"{video_name(source)}_{size}_{run_label}.npz"


def load_decomposition(input_path: Path) -> dict:
    """Load a run saved by run_with_weights. Numbers come back as plain floats and ints"""
    saved = np.load(input_path)
    result = {key: saved[key] for key in saved.files}
    for key in ["low_rank_weight", "sparse_weight", "noise_level", "run_time"]:
        result[key] = float(result[key])
    result["iterations"] = int(result["iterations"])
    result["rank"] = int(result["rank"])
    return result


def run_with_weights(
    matrix: np.ndarray, low_rank_weight: float, sparse_weight: float, noise_level: float,
    output_path: Path, settings: ModuleType,
) -> dict:
    """Run Robust PCA (FISTA) once with given lambdas and save L, S and the main numbers; load them if already saved

    noise_level is only stored, to know later where the lambdas came from
    L and S are saved as float32 to halve the file size
    Output: a dictionary with "low_rank", "sparse", "low_rank_weight", "sparse_weight",
    "noise_level", "run_time", "iterations", "rank", "objective"
    """
    if output_path.exists():
        print(f"Loading saved decomposition: {output_path.name}")
        return load_decomposition(output_path)
    print(f"Running Robust PCA: lambda1 = {low_rank_weight:.4f}, lambda2 = {sparse_weight:.5f}")
    low_rank, sparse, history = rpca_fista(matrix, low_rank_weight, sparse_weight, settings.FISTA_TOLERANCE,
                                           settings.RPCA_MAX_ITERATIONS, verbose=True)
    result = {
        "low_rank": low_rank.astype(np.float32),
        "sparse": sparse.astype(np.float32),
        "low_rank_weight": low_rank_weight,
        "sparse_weight": sparse_weight,
        "noise_level": noise_level,
        "run_time": history["run_time"],
        "iterations": len(history["objective"]),
        "rank": history["rank"][-1],
        "objective": np.array(history["objective"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    print(f"Done in {history['run_time']:.0f} s, {result['iterations']} iterations, rank of L = {result['rank']}")
    return result


def video_run(frames: np.ndarray, source: str, rule: str, settings: ModuleType) -> tuple[dict, np.ndarray]:
    """Robust PCA on a video with one lambda rule: loaded if saved, run and saved otherwise

    Output: the run result and the dancer masks |S| > threshold
    """
    output_path = run_path(source, rule, settings)
    if output_path.exists():
        print(f"Loading saved decomposition: {output_path.name}")
        result = load_decomposition(output_path)
    else:
        matrix = frames_to_matrix(frames)
        low_rank_weight, sparse_weight, noise_level = choose_weights(matrix, rule)
        result = run_with_weights(matrix, low_rank_weight, sparse_weight, noise_level, output_path, settings)
    masks = foreground_masks(result["sparse"], settings.FRAME_HEIGHT, settings.FRAME_WIDTH, settings.MASK_THRESHOLD)
    print(f"Robust PCA, {rule} rule: lambda1 {result['low_rank_weight']:.4f}, lambda2 {result['sparse_weight']:.5f}, "
          f"rank of L {result['rank']}, dancer share {masks.mean():.4f}")
    return result, masks


def learner_masks(settings: ModuleType) -> np.ndarray:
    """Masks of the learner video (main lambda rule), set to False outside its region of interest"""
    learner = settings.LEARNER_VIDEO
    frames = video_frames(learner["url"], learner["start_seconds"], learner["duration_seconds"], settings)
    _, masks = video_run(frames, learner["url"], settings.MAIN_LAMBDA_RULE, settings)
    return keep_region(masks, learner["region_of_interest"])


def sample_frame_image(settings: ModuleType) -> Path:
    """The first frame of the reference window, 4 times larger, as a PNG: used if saved, created otherwise"""
    image_path = settings.RESULTS_DIR / "sample_frame.png"
    if not image_path.exists():
        save_frame_image(reference_frames(settings)[0], image_path, upscale_factor=4)
    return image_path


def simulation_grid(settings: ModuleType) -> dict:
    """Load the saved simulation grid (results/simulation_results.npz), or run it and save it (about 5 minutes)"""
    grid_path = settings.RESULTS_DIR / "simulation_results.npz"
    if grid_path.exists():
        print(f"Loading saved simulation grid: {grid_path.name}")
        return load_results(grid_path)
    results = run_simulation_grid(settings.SIMULATION_SIZE, settings.SIMULATION_RANK_RATIOS, settings.SIMULATION_SPARSITIES,
                                  settings.SIMULATION_TRIALS, settings.SIMULATION_LOW_RANK_WEIGHT,
                                  settings.FISTA_TOLERANCE, settings.RPCA_MAX_ITERATIONS, settings.RANDOM_SEED)
    save_results(results, grid_path)
    return results


# ---------------------------------------------------------------- part B: lambda rules, F1, lighting test

def runs_by_rule(frames: np.ndarray, settings: ModuleType) -> tuple[dict, dict]:
    """One Robust PCA run per lambda rule on the reference video: {rule: run result} and {rule: masks}"""
    results = {}
    masks = {}
    for rule in settings.LAMBDA_RULES:
        results[rule], masks[rule] = video_run(frames, settings.REFERENCE_VIDEO_URL, rule, settings)
    return results, masks


def lit_run_masks(lit_matrix: np.ndarray, change_name: str, main_result: dict, settings: ModuleType) -> dict:
    """Masks of the three methods on a matrix with a light change

    Robust PCA keeps the lambdas of the original video (main_result): the dancers and the noise do not change,
    only the lighting does. Its run is loaded if saved, run and saved otherwise
    Output: {method name: masks}
    """
    output_path = run_path(settings.REFERENCE_VIDEO_URL, f"lighting_{change_name.replace(' ', '_')}", settings)
    result = run_with_weights(lit_matrix, main_result["low_rank_weight"], main_result["sparse_weight"],
                              main_result["noise_level"], output_path, settings)
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    masks = {"Robust PCA": foreground_masks(result["sparse"], height, width, settings.MASK_THRESHOLD)}
    masks.update(baseline_masks(lit_matrix, height, width, settings.MASK_THRESHOLD, settings.CLASSIC_PCA_RANK))
    return masks


def lighting_f1(frames: np.ndarray, main_masks: np.ndarray, main_result: dict, settings: ModuleType) -> dict:
    """Mean F1 of the three methods on the original video and under each light change: {condition: {method: mean F1}}"""
    height, width = settings.FRAME_HEIGHT, settings.FRAME_WIDTH
    matrix = frames_to_matrix(frames)
    truth = load_ground_truth(settings.GROUND_TRUTH_DIR, height, width)
    original = {"Robust PCA": main_masks}
    original.update(baseline_masks(matrix, height, width, settings.MASK_THRESHOLD, settings.CLASSIC_PCA_RANK))
    scores = {"original": mean_f1(evaluate_methods(original, truth))}
    gains = lighting_gains(matrix.shape[1], settings.LIGHTING_RAMP_AMPLITUDE, settings.LIGHTING_STEP_FRAMES,
                           settings.LIGHTING_STEP_GAIN)
    for change_name, change_gains in gains.items():
        print(f"Lighting test: {change_name}")
        masks = lit_run_masks(apply_brightness(matrix, change_gains), change_name, main_result, settings)
        scores[change_name] = mean_f1(evaluate_methods(masks, truth))
    return scores


def run_numbers(result: dict) -> dict:
    """The numbers of one Robust PCA run that the notebook prints: sigma, lambda1, lambda2 and the rank of L"""
    return {"noise_level": float(result["noise_level"]), "low_rank_weight": float(result["low_rank_weight"]),
            "sparse_weight": float(result["sparse_weight"]), "rank": int(result["rank"])}


def compute_part_b(settings: ModuleType) -> dict:
    """Part B from the video: camera drift, one run per lambda rule, the masks of the shown frames, mean F1 with and
    without the light changes

    Output: {"largest_drift", "runs" and "shown_masks" (keyed by rule), "shown_frame_numbers", "shown_frames", "lighting_f1"}
    """
    frames = reference_frames(settings)
    drift = camera_drift(frames, settings.DRIFT_BLOCK_FRAMES)
    results, masks = runs_by_rule(frames, settings)
    main_rule = settings.MAIN_LAMBDA_RULE
    return {
        "largest_drift": float(np.hypot(drift[:, 0], drift[:, 1]).max()),
        "runs": {rule: run_numbers(results[rule]) for rule in results},
        "shown_frame_numbers": [index + 1 for index in SHOWN_FRAMES],
        "shown_frames": frames[SHOWN_FRAMES],
        "shown_masks": {rule: masks[rule][SHOWN_FRAMES] for rule in masks},
        "lighting_f1": lighting_f1(frames, masks[main_rule], results[main_rule], settings),
    }


# ---------------------------------------------------------------- part C: music offset, pixel score, rhythm score

def window_envelope(source: str, start_seconds: float, duration_seconds: float, settings: ModuleType) -> np.ndarray:
    """How loud the sound of one video window is over time (the sound is downloaded only if it is not on disk yet)"""
    audio_path = download_audio(source, settings.RAW_VIDEO_DIR)
    samples = load_audio_window(audio_path, start_seconds, duration_seconds, settings.AUDIO_SAMPLE_RATE)
    return amplitude_envelope(samples, settings.AUDIO_SAMPLE_RATE, settings.AUDIO_ENVELOPE_RATE)


def music_offset(video: dict, settings: ModuleType) -> dict:
    """Offset between the reference window and another video window, from the music, with its reliability check

    video: {"url", "start_seconds", "duration_seconds", ...}, for example settings.LEARNER_VIDEO
    Output: the result of audio_peak_check, plus "seconds" and "frames" (the offset in video frames)
    """
    reference_envelope = window_envelope(settings.REFERENCE_VIDEO_URL, settings.START_SECONDS, settings.DURATION_SECONDS,
                                         settings)
    video_envelope = window_envelope(video["url"], video["start_seconds"], video["duration_seconds"], settings)
    _, lags, correlations = envelope_offset(reference_envelope, video_envelope, settings.AUDIO_MAX_LAG_VALUES,
                                            settings.AUDIO_MIN_OVERLAP_VALUES)
    check = audio_peak_check(lags, correlations, settings.AUDIO_PEAK_DISTANCE_VALUES, settings.AUDIO_EDGE_MARGIN_VALUES,
                             settings.AUDIO_MIN_PEAK_RATIO)
    check["seconds"] = check["lag"] / settings.AUDIO_ENVELOPE_RATE
    check["frames"] = audio_offset_frames(check["lag"], settings.AUDIO_ENVELOPE_RATE, settings.FRAMES_PER_SECOND)
    print(f"Music offset of {video_name(video['url'])}: {check['seconds']:+.2f} s ({check['frames']:+d} frames), "
          f"ratio to the next peak {check['ratio']:.2f}, at the edge of the search: {check['at edge']}, "
          f"reliable: {check['reliable']}")
    return check


def silhouettes(
    reference_masks: np.ndarray, learner_masks: np.ndarray, start_offset: int, max_shift: int, settings: ModuleType
) -> tuple[np.ndarray, np.ndarray]:
    """Both videos cropped to their dancer box and resized to the same square (see comparison_silhouettes)"""
    reference_silhouettes, learner_silhouettes, _, _ = comparison_silhouettes(
        reference_masks, learner_masks, start_offset, max_shift, settings.SILHOUETTE_OUTLIER_SHARE,
        settings.SILHOUETTE_WIDTH, settings.SILHOUETTE_HEIGHT,
    )
    return reference_silhouettes, learner_silhouettes


def search_scores(reference_masks: np.ndarray, learner_masks: np.ndarray, settings: ModuleType) -> dict:
    """Pixel score with its chance level, and the rhythm score for every offset within +-5 s of the start offset

    Output: {"pixel": {"score", "chance level"}, "search": {"offset", "offsets_tried", "correlation_by_offset"}}
    """
    start, shift, overlap = settings.LEARNER_START_OFFSET_FRAMES, settings.MAX_OFFSET_FRAMES, settings.MIN_OVERLAP_FRAMES
    reference_silhouettes, learner_silhouettes = silhouettes(reference_masks, learner_masks, start, shift, settings)
    # The pixel score is the best mean IoU over the offsets
    _, _, mean_by_offset = find_offset(reference_silhouettes, learner_silhouettes, start, shift, overlap)
    chance, _ = iou_chance_level(reference_silhouettes, learner_silhouettes, start, shift, overlap,
                                 settings.PIXEL_CHANCE_REPEATS, settings.RANDOM_SEED, settings.CHANCE_PERCENTILE)
    reference_curve = smoothed_motion_curve(reference_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    learner_curve = smoothed_motion_curve(learner_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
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
    reference_silhouettes, learner_silhouettes = silhouettes(reference_masks, learner_masks, offset, 0, settings)
    reference_curve = smoothed_motion_curve(reference_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    learner_curve = smoothed_motion_curve(learner_silhouettes, settings.RHYTHM_SMOOTHING_FRAMES)
    min_shift, percentile = settings.RHYTHM_MIN_CIRCULAR_SHIFT_FRAMES, settings.CHANCE_PERCENTILE
    rhythm = rhythm_score(reference_curve, learner_curve, offset, 0, settings.MIN_OVERLAP_FRAMES,
                          settings.RHYTHM_LOCAL_WINDOW_FRAMES, settings.NUMBER_OF_DROPS)
    rhythm["chance level"], _ = rhythm_chance_level(reference_curve, learner_curve, offset, 0, settings.MIN_OVERLAP_FRAMES,
                                                    min_shift, percentile)
    unison = passage_selection(len(reference_curve) + 1, settings.UNISON_PASSAGES_SECONDS, settings.START_SECONDS,
                               settings.FRAMES_PER_SECOND)
    unison_chance, _ = selected_chance_level(reference_curve, learner_curve, offset, unison, min_shift, percentile)
    return {
        "rhythm": rhythm,
        "unison": {"score": selected_correlation(reference_curve, learner_curve, offset, unison), "chance level": unison_chance},
        "reference_silhouettes": reference_silhouettes,
        "learner_silhouettes": learner_silhouettes,
    }


def compute_part_c(settings: ModuleType) -> dict:
    """Part C from the videos: the learner against the reference, at the music offset and for every offset

    Output: {"offset", "pixel", "search" (rhythm score by offset), "rhythm" (at the music offset), "unison"}
    """
    _, reference_masks = video_run(reference_frames(settings), settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE,
                                   settings)
    masks = learner_masks(settings)
    offset = music_offset(settings.LEARNER_VIDEO, settings)
    known = known_offset_scores(reference_masks, masks, offset["frames"], settings)
    searched = search_scores(reference_masks, masks, settings)
    return {
        "offset": {"seconds": offset["seconds"], "frames": offset["frames"]},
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
    result, _ = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
    shown = slice(settings.DECOMPOSITION_GIF_START_FRAME, settings.DECOMPOSITION_GIF_START_FRAME + settings.GIF_FRAMES)
    background = matrix_to_frames(result["low_rank"], height, width)[shown]
    dancers = np.abs(matrix_to_frames(result["sparse"], height, width)[shown]) * settings.GIF_DANCER_GAIN
    return side_by_side([frames[shown], background, dancers])


def lighting_video(settings: ModuleType) -> np.ndarray:
    """Around the sudden drop of light at frame 100: the video with the drop, the median's masks and Robust PCA's masks"""
    frames = reference_frames(settings)
    main_result, _ = video_run(frames, settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE, settings)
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
    _, reference_masks = video_run(reference_frames(settings), settings.REFERENCE_VIDEO_URL, settings.MAIN_LAMBDA_RULE,
                                   settings)
    offset = music_offset(settings.LEARNER_VIDEO, settings)["frames"]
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


# ---------------------------------------------------------------- notebook_data/: write, read, and the notebook's loaders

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


def read_part_c(data_dir: Path) -> dict:
    """Part C from notebook_data/, in the same form as compute_part_c"""
    part_c = read_json(data_dir / "part_c.json")
    for group, key in PART_C_CURVES:
        part_c[group][key] = np.array(part_c[group][key])
    return part_c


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


# ---------------------------------------------------------------- main.py

def print_summary(part_b: dict, part_c: dict) -> None:
    """The main numbers of the notebook, printed at the end of main.py"""
    for condition, scores in part_b["lighting_f1"].items():
        print(f"Mean F1, {condition}: Robust PCA {scores['Robust PCA']:.3f}, classic PCA {scores['classic PCA']:.3f}, "
              f"temporal median {scores['temporal median']:.3f}")
    print(f"Pixel score {part_c['pixel']['score']:.3f}, chance level {part_c['pixel']['chance level']:.3f}")
    print(f"Rhythm score at the music offset {part_c['rhythm']['score']:.3f}, "
          f"chance level {part_c['rhythm']['chance level']:.3f}")
    print(f"Unison passages {part_c['unison']['score']:.3f}, chance level {part_c['unison']['chance level']:.3f}")


def write_notebook_data(settings: ModuleType) -> None:
    """Compute everything the notebook shows (runs loaded from results/ if saved) and write it to notebook_data/"""
    data_dir = settings.NOTEBOOK_DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Part A: sample frame and simulation grid ===")
    shutil.copy(sample_frame_image(settings), data_dir / "sample_frame.png")
    save_results(simulation_grid(settings), data_dir / "simulation_results.npz")
    print("\n=== Part B: the reference video ===")
    part_b = compute_part_b(settings)
    save_part_b(part_b, data_dir)
    print("\n=== Part C: the learner video ===")
    part_c = compute_part_c(settings)
    write_json(part_c, data_dir / "part_c.json")
    print("\n=== GIFs ===")
    for name, build_video in GIF_BUILDERS.items():
        save_gif(build_video(settings), settings.FRAMES_PER_SECOND, data_dir / name)
    print("\n=== Summary ===")
    print_summary(part_b, part_c)
    print(f"Notebook data written to {data_dir}")
