"""Video and sound files: download, cut, resize, grayscale, frames <-> matrix, camera drift, sound window"""

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yt_dlp
from PIL import Image


def check_ffmpeg_installed() -> None:
    """Stop with a clear message if ffmpeg is not installed"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found: install it from https://ffmpeg.org "
                           "(for example brew install ffmpeg on macOS, sudo apt install ffmpeg on Linux)")


def video_id(url: str) -> str:
    """The id of a YouTube video, after "v=" in its link (for example gSm-eTRl9JE): used to name its files"""
    return url.split("v=")[1].split("&")[0]


def download_video(url: str, output_dir: Path) -> Path:
    """Download a video with yt-dlp, unless it is already on disk

    Output: the path of the .mp4 file, <video id>.mp4
    """
    video_path = output_dir / f"{video_id(url)}.mp4"
    if video_path.exists():
        return video_path
    print("Downloading the video...")
    options = {
        # Video only, at most 720p: we shrink it to 160 x 90 anyways
        # SDR: an HDR video turned into gray without tone mapping has the wrong contrast
        "format": "bestvideo[height<=720][ext=mp4][dynamic_range=SDR]",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])
    return video_path


def download_audio(url: str, output_dir: Path) -> Path:
    """Download the sound track of a video with yt-dlp, unless it is already on disk

    The video files only hold the images, so the sound is downloaded on its own
    Output: the path of the sound file, <video id>_audio.m4a
    """
    audio_path = output_dir / f"{video_id(url)}_audio.m4a"
    if audio_path.exists():
        return audio_path
    print("Downloading the sound...")
    options = {
        "format": "bestaudio[ext=m4a]",
        "outtmpl": str(output_dir / "%(id)s_audio.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])
    return audio_path


def prepare_video(
    url: str, frames_dir: Path, raw_video_dir: Path, start_seconds: float, duration_seconds: float,
    frames_per_second: int, frame_width: int, frame_height: int,
) -> np.ndarray:
    """Go from a YouTube link to an array of frames: download the video if needed, then cut the window with ffmpeg

    ffmpeg keeps the window, samples the frames, resizes them and converts them to gray. Old frames in frames_dir are deleted
    Output: a float array of shape (T, height, width) with values in [0, 1]
    """
    video_path = download_video(url, raw_video_dir)
    check_ffmpeg_installed()
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    # gray16le: 16-bit gray levels, so small changes are not rounded away (needed to measure the noise)
    video_filter = f"fps={frames_per_second},scale={frame_width}:{frame_height},format=gray16le"
    command = [
        "ffmpeg", "-loglevel", "error",
        "-ss", str(start_seconds),
        "-t", str(duration_seconds),
        "-i", str(video_path),
        "-vf", video_filter,
        str(frames_dir / "frame_%04d.png"),
    ]
    subprocess.run(command, check=True)
    frames = []
    for frame_path in sorted(frames_dir.glob("frame_*.png")):
        image = Image.open(frame_path)  # 16-bit grayscale PNG: values from 0 to 65535
        frames.append(np.asarray(image, dtype=np.float64) / 65535.0)
    return np.stack(frames)


def frames_to_matrix(frames: np.ndarray) -> np.ndarray:
    """Turn frames of shape (T, height, width) into a matrix of shape (height * width, T)

    Each frame is flattened row by row into one column
    """
    number_of_frames = frames.shape[0]
    return frames.reshape(number_of_frames, -1).T


def matrix_to_frames(matrix: np.ndarray, frame_height: int, frame_width: int) -> np.ndarray:
    """Turn a matrix of shape (height * width, T) back into frames of shape (T, height, width)"""
    number_of_frames = matrix.shape[1]
    return matrix.T.reshape(number_of_frames, frame_height, frame_width)


def camera_drift(frames: np.ndarray, block_frames: int) -> np.ndarray:
    """Slow camera move (pan or tilt) over the clip

    We cut the video into blocks of block_frames frames and take the median image of each block (the dancers move,
    so they mostly disappear from the median). Phase correlation then finds the shift (in pixels) that best moves
    the first block's image onto each block's image
    Output: array of shape (number of blocks, 2): the shift (right, down) of each block, in pixels
    """
    block_starts = np.arange(0, len(frames) - block_frames + 1, block_frames)
    first_image = np.median(frames[:block_frames], axis=0).astype(np.float32)
    shifts = np.zeros((len(block_starts), 2))
    for position, start in enumerate(block_starts):
        block_image = np.median(frames[start:start + block_frames], axis=0).astype(np.float32)
        shifts[position], _ = cv2.phaseCorrelate(first_image, block_image)
    return shifts


def load_audio_window(audio_path: Path, start_seconds: float, duration_seconds: float, sample_rate: int) -> np.ndarray:
    """Cut a time window of the sound with ffmpeg, in mono at a low sample rate

    ffmpeg writes 16-bit samples to its output, which we read directly (no file)
    Output: a float array of samples between -1 and 1
    """
    check_ffmpeg_installed()
    command = [
        "ffmpeg", "-loglevel", "error",
        "-ss", str(start_seconds),
        "-t", str(duration_seconds),
        "-i", str(audio_path),
        "-ac", "1",  # mono
        "-ar", str(sample_rate),
        "-f", "s16le", "-",
    ]
    raw_bytes = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw_bytes, dtype=np.int16) / 32768
