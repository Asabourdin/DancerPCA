"""Tests for the frames <-> matrix conversion, and for reusing files already on disk"""

import numpy as np
from PIL import Image

from rpca_dance.audio import download_audio
from rpca_dance.video import (
    EXTRACTION_FILE, download_video, extraction_description, frames_are_ready, frames_to_matrix, is_url,
    matrix_to_frames, prepare_video,
)

# A video id that does not exist on YouTube: if the code contacted YouTube, yt-dlp would raise an error
UNKNOWN_VIDEO_URL = "https://www.youtube.com/watch?v=not_a_real_id"


def test_round_trip_gives_back_the_same_frames():
    random_generator = np.random.default_rng(0)
    frames = random_generator.random((5, 3, 4))  # 5 frames of 3 x 4 pixels
    matrix = frames_to_matrix(frames)
    assert matrix.shape == (12, 5)
    frames_back = matrix_to_frames(matrix, frame_height=3, frame_width=4)
    assert np.array_equal(frames, frames_back)


def test_each_column_is_one_frame():
    frames = np.arange(2 * 2 * 3).reshape(2, 2, 3)  # 2 frames of 2 x 3 pixels
    matrix = frames_to_matrix(frames)
    assert np.array_equal(matrix[:, 1], frames[1].ravel())


def test_is_url():
    assert is_url("https://www.youtube.com/watch?v=gSm-eTRl9JE")
    assert not is_url("data/raw/learner.mp4")


def test_saved_video_and_audio_are_used_without_contacting_youtube(tmp_path):
    saved_video = tmp_path / "not_a_real_id.mp4"
    saved_audio = tmp_path / "not_a_real_id_audio.m4a"
    saved_video.write_bytes(b"")
    saved_audio.write_bytes(b"")
    assert download_video(UNKNOWN_VIDEO_URL, tmp_path) == saved_video
    assert download_audio(UNKNOWN_VIDEO_URL, tmp_path) == saved_audio


def test_saved_frames_are_reused_when_the_settings_match(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    pixel_values = np.full((9, 16), 65535 // 2, dtype=np.uint16)  # one grey 16 x 9 frame
    Image.fromarray(pixel_values).save(frames_dir / "frame_0001.png")
    description = extraction_description(UNKNOWN_VIDEO_URL, 24.0, 50.0, 8, 16, 9)
    (frames_dir / EXTRACTION_FILE).write_text(description)
    # Same settings: the frames are loaded, nothing is downloaded (the raw video folder stays empty)
    frames = prepare_video(UNKNOWN_VIDEO_URL, frames_dir, tmp_path / "raw", 24.0, 50.0, 8, 16, 9)
    assert frames.shape == (1, 9, 16)
    assert abs(frames[0, 0, 0] - 0.5) < 0.001
    assert not (tmp_path / "raw").exists()
    # Another window: the frames must be extracted again
    other_description = extraction_description(UNKNOWN_VIDEO_URL, 20.0, 50.0, 8, 16, 9)
    assert not frames_are_ready(frames_dir, other_description)
