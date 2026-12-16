"""Step 1: download the supplied sample and transcribe it with Whisper tiny.en."""

import argparse
from pathlib import Path

import requests

from .audio_utils import transcribe_audio

SAMPLE_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/hTqGqoC-LrW6S79HjuJUkg/trimmed-02.wav"


# Download the lab audio only when it is missing; reject unsuccessful HTTP responses.
def download_sample(path: Path) -> Path:
    if not path.exists():
        response = requests.get(SAMPLE_URL, timeout=(5, 30))
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


# Run the download step alone or continue to the introductory English transcription model.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    sample = download_sample(Path(__file__).resolve().parent.parent / "sample-meeting.wav")
    if args.download_only:
        print(f"Sample downloaded: {sample}")
    else:
        print(transcribe_audio(str(sample), model_id="openai/whisper-tiny.en"))


if __name__ == "__main__":
    main()
