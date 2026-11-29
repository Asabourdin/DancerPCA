"""All parameters of the project in one place.

Paths are built from the location of this file, so they work the same
from main.py and from the notebook, on any computer.
"""

from pathlib import Path

# ---------------------------------------------------------------- The two videos
# Change these blocks to run the whole project on other videos (python main.py). Each video needs a fixed camera
# during its window. The hand-made masks of ground_truth/ (used for the F1 scores and the lighting test) only exist
# for the default reference video.

# Reference: CORTIS "GO" dance practice, window with a fixed camera from 0:24 to 1:14
REFERENCE_VIDEO_URL = "https://www.youtube.com/watch?v=gSm-eTRl9JE"
START_SECONDS = 24.0
DURATION_SECONDS = 50.0
# Unison passages (all members do the same moves), in seconds of the reference video: 0:26 to 0:36 and 0:46 to 0:53
UNISON_PASSAGES_SECONDS = [(26.0, 36.0), (46.0, 53.0)]

# Learner: a group cover of the same choreography on an outdoor stage, from 0:20 (the moment of the song where the
# reference window starts, checked by ear) to 1:10
# region_of_interest: (top, bottom, left, right) at 160 x 90, bottom and right excluded, or None for the whole frame;
# the motion is measured only inside it. Here it leaves out the passers-by on the left, the right edge and the bunting
LEARNER_VIDEO = {
    "url": "https://www.youtube.com/watch?v=b8tOGBS7Zrw",
    "start_seconds": 20.0,
    "duration_seconds": 50.0,
    "region_of_interest": (28, 74, 46, 146),
}


# ---------------------------------------------------------------- Paths
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_VIDEO_DIR = PROJECT_ROOT / "data" / "raw"  # downloaded videos and sounds
FRAMES_DIR = PROJECT_ROOT / "data" / "frames"  # one folder of frames per video
GROUND_TRUTH_DIR = PROJECT_ROOT / "ground_truth"  # hand-made masks, tracked by git
RESULTS_DIR = PROJECT_ROOT / "results"
DECOMPOSITIONS_DIR = RESULTS_DIR / "decompositions"  # saved Robust PCA runs
NOTEBOOK_DATA_DIR = PROJECT_ROOT / "notebook_data"  # small results the notebook reads (tracked by git), written by main.py


# ---------------------------------------------------------------- Frames
# Sampling and frame size: 50 s at 8 fps gives 400 frames
FRAMES_PER_SECOND = 8
FRAME_WIDTH = 160
FRAME_HEIGHT = 90


# ---------------------------------------------------------------- Robust PCA
# Proximal gradient descent (toy example): stop when the objective drops by less than this (relative)
RPCA_TOLERANCE = 1e-7
RPCA_MAX_ITERATIONS = 2000

# Toy example (4 pixels, 3 frames): weights lambda1 (low rank) and lambda2 (sparse)
TOY_LOW_RANK_WEIGHT = 0.1
TOY_SPARSE_WEIGHT = 0.05

# Video: two rules to choose lambda1 and lambda2 (see choose_weights in rpca_dance/rpca.py)
# "noise": both from the noise level sigma (LASSO)
# "candes": lambda1 from the noise level, lambda2 = lambda1 / sqrt(max(n, m))
LAMBDA_RULES = ["noise", "candes"]
# Rule used for the masks, the baselines comparison and part 2 (confirmed by the F1 scores)
MAIN_LAMBDA_RULE = "candes"

# FISTA (accelerated proximal gradient): its objective can go up for a step,
# so it stops when ||L_new - L_old||_F / ||L_new||_F < this value
FISTA_TOLERANCE = 1e-5


# ---------------------------------------------------------------- Simulations and the CVXPY check
# Phase transition diagram, noiseless, n x n matrices
RANDOM_SEED = 0
SIMULATION_SIZE = 100
SIMULATION_RANK_RATIOS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # r / n
SIMULATION_SPARSITIES = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # rho
SIMULATION_TRIALS = 3
# lambda1 for the simulations; lambda2 = lambda1 / sqrt(n)
SIMULATION_LOW_RANK_WEIGHT = 0.1
# Success: ||L_hat - L0||_F < factor * lambda1 * sqrt(r) and rank(L_hat) = r
SIMULATION_SUCCESS_FACTOR = 3

# CVXPY check on a small random problem
SDP_CHECK_SIZE = 30
SDP_CHECK_RANK = 2
SDP_CHECK_SPARSITY = 0.05
# Tight tolerance so that our solver and CVXPY are compared at their real optimum
SDP_CHECK_TOLERANCE = 1e-9
SDP_CHECK_MAX_ITERATIONS = 20000


# ---------------------------------------------------------------- Masks, baselines and the lighting test
# A pixel belongs to a dancer when |S| is above this value (pixels are in [0, 1])
MASK_THRESHOLD = 0.1
CLASSIC_PCA_RANK = 1

# Camera drift check: median image of each block of this many frames (2 s), compared with the first block
DRIFT_BLOCK_FRAMES = 16

# Lighting test: artificial brightness changes added to M
# Slow ramp: the gain goes from 1 - amplitude (first frame) to 1 + amplitude (last frame)
LIGHTING_RAMP_AMPLITUDE = 0.2
# Sudden drop, like a phone's auto-exposure, at frame 100 and in the middle of the clip (frame 200)
LIGHTING_STEP_FRAMES = [100, 200]
LIGHTING_STEP_GAIN = 0.8


# ---------------------------------------------------------------- Part 2: pixel score and rhythm score
# Common size (width, height) of the silhouettes
SILHOUETTE_WIDTH = 64
SILHOUETTE_HEIGHT = 64
# The silhouette box drops this share of the most extreme dancer pixels on each side (stray pixels)
SILHOUETTE_OUTLIER_SHARE = 0.01

# Time alignment: learner frame t is compared with reference frame t + offset
# The offset search starts from 0 (the windows were chosen by ear) and tries +-40 frames (5 s)
LEARNER_START_OFFSET_FRAMES = 0
MAX_OFFSET_FRAMES = 40
# An offset must leave at least this many pairs of frames to be considered
MIN_OVERLAP_FRAMES = 80

# Chance level of the pixel score: learner frames shuffled this many times, same offset search each time
PIXEL_CHANCE_REPEATS = 100

# Motion rhythm score: moving average over this many frames, the same for both videos
RHYTHM_SMOOTHING_FRAMES = 3
# Chance level: circular shifts of the learner curve of at least this many frames (2 s)
RHYTHM_MIN_CIRCULAR_SHIFT_FRAMES = 16
# All chance levels: this percentile of the chance values
CHANCE_PERCENTILE = 95
# Sliding window for the local correlation (2 s); its lowest values are where the rhythm is lost
RHYTHM_LOCAL_WINDOW_FRAMES = 16
# Number of moments where the rhythm is lost, at least 2 s apart
NUMBER_OF_DROPS = 3

# Offset from the music: the sound of each window, mono, at a low sample rate
AUDIO_SAMPLE_RATE = 8000
# Loudness curve: one value every 10 ms (100 values per second)
AUDIO_ENVELOPE_RATE = 100
# The offset is searched within +-2 s (200 values), with at least 10 s of overlap
AUDIO_MAX_LAG_VALUES = 200
AUDIO_MIN_OVERLAP_VALUES = 1000


# ---------------------------------------------------------------- The GIFs of the notebook
# 48 frames = 6 s at 8 fps
GIF_FRAMES = 48
# Decomposition (video | L | |S|) and learner silhouettes: from 0:26 in the reference, the start of the first unison passage
DECOMPOSITION_GIF_START_FRAME = 16
LEARNER_GIF_START_FRAME = 16
# Lighting test: 3 s before and 3 s after the drop at frame 100
LIGHTING_GIF_START_FRAME = 76
# |S| is multiplied by this value so the dancers are easier to see
GIF_DANCER_GAIN = 3.0
# The 64 x 64 silhouettes are shown 2 times larger
SILHOUETTE_GIF_UPSCALE = 2
