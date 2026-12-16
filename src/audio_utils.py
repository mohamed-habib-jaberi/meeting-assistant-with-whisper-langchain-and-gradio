"""Shared audio validation and cached Whisper inference for the lab scripts."""

import atexit
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path


class UserFacingError(ValueError):
    """An expected problem that can safely be explained in the interface."""


# Validate the uploaded path before loading a model or sending requests to IBM.
def validate_audio(audio_file: str | None, max_audio_mb: int = 100) -> Path:
    if not audio_file:
        raise UserFacingError("Upload an audio file first.")
    path = Path(audio_file)
    if not path.is_file():
        raise UserFacingError("The audio file is unavailable. Upload it again.")
    size = path.stat().st_size
    if size == 0:
        raise UserFacingError("The audio file is empty.")
    if size > max_audio_mb * 1024 * 1024:
        raise UserFacingError(f"Choose an audio file smaller than {max_audio_mb} MB.")
    return path


# Prefer the system FFmpeg, otherwise make the bundled executable available to Transformers.
@lru_cache(maxsize=1)
def ensure_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable

    from imageio_ffmpeg import get_ffmpeg_exe

    # Use a process-local directory so installation does not require sudo or system changes.
    directory = tempfile.mkdtemp(prefix="meeting-assistant-ffmpeg-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    target = Path(directory) / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    shutil.copy2(get_ffmpeg_exe(), target)
    os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
    return str(target)


# Load each Whisper model once instead of recreating it for every uploaded recording.
@lru_cache(maxsize=2)
def get_whisper_pipeline(model_id: str):
    ensure_ffmpeg()
    import torch
    from transformers import pipeline

    # Use CUDA when available; CPU remains the portable default on other machines.
    use_cuda = torch.cuda.is_available()
    return pipeline(
        "automatic-speech-recognition",
        model=model_id,
        chunk_length_s=30,
        device=0 if use_cuda else -1,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        model_kwargs={"use_safetensors": True},
    )


# Convert the uploaded recording into plain transcript text using the cached pipeline.
def transcribe_audio(
    audio_file: str | None,
    model_id: str = "openai/whisper-medium",
    batch_size: int = 1,
    max_audio_mb: int = 100,
) -> str:
    path = validate_audio(audio_file, max_audio_mb)
    prediction = get_whisper_pipeline(model_id)(str(path), batch_size=batch_size)
    text = prediction.get("text", "").strip()
    if not text:
        raise UserFacingError("No speech was detected. Try a clearer or different recording.")
    return text
