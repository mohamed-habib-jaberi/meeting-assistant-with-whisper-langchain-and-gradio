# Validation record

Checked on **15 December 2026**, on **macOS arm64 with Python 3.12.16**.

## Completed checks

| Check | Result |
| --- | --- |
| Fresh virtual environment and dependency installation | Passed |
| `python -m pip check` | No broken requirements |
| Offline regression tests | 13 tests passed |
| Ruff lint and formatting | Passed |
| Python source compilation | Passed |
| Completed Gradio application | Started at `http://127.0.0.1:5001` |
| Browser interface | Upload input, Submit/Clear controls and download output visible |
| Submit without an audio file | Displayed `Upload an audio file first.` |
| Supplied audio download | Downloaded successfully; 55.98 seconds at 48 kHz |
| Actual Whisper inference | `openai/whisper-tiny.en` produced a transcript on CPU |
| Audio decoding | Worked using the FFmpeg executable supplied by `imageio-ffmpeg` |

The Whisper check exercised the actual sample download, model loading, audio decoding, chunked inference and transcript extraction. It used the introductory `tiny.en` model, not the final application's default `whisper-medium` model.

The resulting transcript discusses a financial earnings call, including risk, capital ratio, forecast revenue and an upcoming IPO. Its word accuracy was not measured against a reference transcript. Transformers emitted a deprecation warning and an attention-mask warning during this check; transcription still completed.

The offline tests use controlled IBM and transcription doubles. They verify input validation, accented-character preservation, prompt inputs, empty or truncated correction responses, overlong transcripts, empty minutes, UTF-8 output and separate download paths. They do not evaluate an IBM model's output quality.

## Dependency compatibility

The verified environment uses Gradio 6.10.0, Transformers 4.51.3, PyTorch 2.6.0, NumPy 1.26.4, LangChain Core 1.9.5, LangChain IBM 1.1.2, IBM SDK 1.9.2, FastAPI 0.115.9 and Pydantic 2.10.3.

Gradio 6.33.0 conflicted with Transformers' Hugging Face Hub constraint. The original lab's Gradio 5.9.0 also conflicted with the newer LangSmith WebSocket requirement. The retained combination installed successfully and passed `pip check`.

Python 3.10 and 3.11 are within the intended setup range but were not tested in this run. Managed CloudIDE authentication was not tested.

## Remaining live validation

- IBM authentication and availability of the configured Granite model.
- The actual terminology-correction and meeting-minutes requests.
- Full Whisper medium inference on the target machine.
- Downloading minutes produced by real IBM inference and reviewing them against the recording.

To validate these, configure `.env`, run `python -m src.simple_llm`, and then upload the sample in `python -m src.speech_analyzer`.

Port 5000 was occupied by macOS Control Center during local checks, so the preview used `APP_PORT=5001`. The source default remains 5000 for the lab.

## Publication status

The project remains local. No GitHub repository was created and no code was pushed.
