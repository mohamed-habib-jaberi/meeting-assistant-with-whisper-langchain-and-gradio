"""Step 2: an audio-to-text Gradio app with the completed Whisper exercise."""

import logging

import gradio as gr

from .audio_utils import UserFacingError, transcribe_audio
from .speech_analyzer import Settings


# Transcribe an uploaded recording with the introductory English-only model.
def transcript_audio(audio_file: str | None) -> str:
    try:
        return transcribe_audio(audio_file, model_id="openai/whisper-tiny.en")
    except UserFacingError as error:
        raise gr.Error(str(error)) from None
    except Exception as error:
        logging.getLogger(__name__).error("Transcription failed (%s).", type(error).__name__)
        raise gr.Error(
            "The audio could not be transcribed. Check its format and try again."
        ) from None


# Launch the transcription-only interface without requiring IBM credentials.
def main() -> None:
    settings = Settings.from_env()
    gr.Interface(
        fn=transcript_audio,
        inputs=gr.Audio(sources=["upload"], type="filepath"),
        outputs=gr.Textbox(label="Transcript"),
        title="Audio Transcription App",
        description="Upload an English recording to transcribe it with Whisper tiny.en.",
        flagging_mode="never",
    ).queue(default_concurrency_limit=1).launch(
        server_name=settings.host, server_port=settings.port, share=False
    )


if __name__ == "__main__":
    main()
