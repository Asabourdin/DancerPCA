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
    #Troubleshoot for runs outside of my dev env
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found: install it with: brew install ffmpeg"
        )


def is_url(source: str) -> bool:
    """Return True if the source looks like a web address, False for a local path"""
    #-> to manage download
    return source.startswith("http://") or source.startswith("https://")


def video_name(source: str) -> str:
    """Short name of a video, used for its folders and saved files

    YouTube link: the video id after "v=" (for example gSm-eTRl9JE); local file: the file name without extension
    """
    if is_url(source) and "v=" in source:
        after_id_marker = source.split("v=")[1]
        return after_id_marker.split("&")[0]
    return Path(source).stem


def download_video(url: str, output_dir: Path) -> Path:
    """Download a video with yt-dlp, unless it is already dwnld

    Inputs: the video URL and the folder where the file goes
    Output: the path of the downloaded .mp4 file
    """
    # Already on disk: use it, without contacting YouTube (works offline)
    saved_path = output_dir / f"{video_name(url)}.mp4"
    if saved_path.exists():
        print(f"Video already downloaded: {saved_path}")
        return saved_path
    output_dir.mkdir(parents=True, exist_ok=True)
    options = {
        # Video only, at most 720p: we shrink it to 160 x 90 anyways
        # SDR first: an HDR video turned into gray without tone mapping has the wrong contrast
        "format": "bestvideo[height<=720][ext=mp4][dynamic_range=SDR]/bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=False)
        video_path = Path(downloader.prepare_filename(info))
        if video_path.exists():
            print(f"Video already downloaded: {video_path}")
            return video_path
        print("Downloading the video...")
        downloader.download([url])
    return video_path


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    start_seconds: float,
    duration_seconds: float,
    frames_per_second: int,
    frame_width: int,
    frame_height: int,
) -> None:
    """Cut a time window from the video and save it as small PNG frames

    ffmpeg does all the work: it keeps the window, samples the frames resizes them and converts them to gray. Old frames in frames_dir are deleted.
    """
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
    print("Extracting frames with ffmpeg...")
    subprocess.run(command, check=True)


def load_frames(frames_dir: Path) -> np.ndarray:
    """Load the PNG frames of a folder, in order

    Output: a float array of shape (T, height, width) with values in [0, 1]
    """
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if len(frame_paths) == 0:
        raise FileNotFoundError(f"No frames found in {frames_dir}")
    frames = []
    for frame_path in frame_paths:
        image = Image.open(frame_path)  # 16-bit grayscale PNG: values from 0 to 65535
        frames.append(np.asarray(image, dtype=np.float64) / 65535.0)
    return np.stack(frames)


# Small text file saved next to the frames: which video and which settings they come from
EXTRACTION_FILE = "extraction.txt"


def extraction_description(
    source: str, start_seconds: float, duration_seconds: float, frames_per_second: int, frame_width: int, frame_height: int
) -> str:
    """One line that describes a frame extraction: the video and every setting that changes the frames"""
    return (f"source={source} start={start_seconds} duration={duration_seconds} "
            f"fps={frames_per_second} size={frame_width}x{frame_height}")


def frames_are_ready(frames_dir: Path, description: str) -> bool:
    """True if frames_dir already holds frames extracted with exactly these settings"""
    description_path = frames_dir / EXTRACTION_FILE
    if not description_path.exists():
        return False
    return description_path.read_text() == description


def prepare_video(
    source: str,
    frames_dir: Path,
    raw_video_dir: Path,
    start_seconds: float,
    duration_seconds: float,
    frames_per_second: int,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Go from a URL or a local file to an array of frames

    If frames_dir already holds the frames of this video with the same settings, they are loaded as they are
    Output: a float array of shape (T, height, width) with values in [0, 1]
    """
    description = extraction_description(source, start_seconds, duration_seconds, frames_per_second, frame_width, frame_height)
    if frames_are_ready(frames_dir, description):
        # Same video and same settings as last time: reuse the frames, no download and no ffmpeg
        return load_frames(frames_dir)
    if is_url(source):
        #if the source is a url then the first step is to download the video
        video_path = download_video(source, raw_video_dir)
    else:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
    extract_frames(
        video_path, frames_dir, start_seconds, duration_seconds,
        frames_per_second, frame_width, frame_height,
    )
    (frames_dir / EXTRACTION_FILE).write_text(description)
    return load_frames(frames_dir)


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


def download_audio(url: str, output_dir: Path) -> Path:
    """Download the sound track of a video with yt-dlp, unless it is already downloaded

    The video files only hold the images, so the sound is downloaded on its own, as <id>_audio.<ext>
    Output: the path of the audio file
    """
    # Already on disk: use it, without contacting YouTube (works offline)
    saved_paths = sorted(output_dir.glob(f"{video_name(url)}_audio.*"))
    if len(saved_paths) > 0:
        print(f"Audio already downloaded: {saved_paths[0]}")
        return saved_paths[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "outtmpl": str(output_dir / "%(id)s_audio.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=False)
        audio_path = Path(downloader.prepare_filename(info))
        if audio_path.exists():
            print(f"Audio already downloaded: {audio_path}")
            return audio_path
        print("Downloading the audio...")
        downloader.download([url])
    return audio_path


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
