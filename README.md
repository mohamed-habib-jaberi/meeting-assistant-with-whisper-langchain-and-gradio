# Meeting Assistant with Whisper, LangChain, and Gradio

Turn an audio recording into a transcript, then into meeting minutes with a summary, key points, decisions, and action items.

The project uses **Whisper** for speech recognition, **IBM watsonx** for text processing, **LangChain** to organize generation, and **Gradio** for the interface.

## Interface preview

![Audio transcription interface](docs/assets/audio-transcription-interface.png)

This screenshot shows the transcription stage with a 56-second recording loaded. The output is still empty: select **Submit** to start transcription. The full assistant also generates meeting minutes and provides a downloadable text file.

## How does the application work?

```mermaid
flowchart TD
    A[Upload a recording] --> B[Whisper transcribes speech]
    B --> C[Clean the text]
    C --> D[IBM corrects terms using context]
    D --> E[LangChain prepares the meeting-minutes prompt]
    E --> F[IBM generates minutes]
    F --> G[Read and download the result]
```

1. **Upload audio**: choose an MP3 or WAV file from your computer.
2. **Transcribe**: Whisper converts speech into text.
3. **Prepare the text**: the application preserves accents and removes unwanted characters; IBM corrects terms when their meaning is clear.
4. **Generate minutes**: LangChain sends IBM instructions to produce a summary, key points, decisions, and action items.
5. **Review the result**: read the minutes in the interface and download the text file.

Whisper runs on your computer. Correction and meeting-minutes generation use the online IBM service. The application processes recorded files rather than listening to live meetings.

## Component roles

| Component | Purpose |
| --- | --- |
| **Gradio** | Displays the audio upload, player, Submit button, and results. |
| **Whisper** | Converts speech into text. |
| **Transformers and PyTorch** | Load and run Whisper. |
| **FFmpeg** | Reads and decodes audio files. |
| **IBM watsonx** | Corrects the transcript and generates meeting minutes. |
| **LangChain** | Connects the instructions, IBM model, and returned text. |
| **`.env` configuration** | Stores your IBM credentials and local settings. |

## Run the project locally

Follow [lab-instructions.md](lab-instructions.md) to install dependencies, prepare `.env`, and troubleshoot technical issues. Run every command from the `lab2` directory with your Python environment activated.

### Try transcription only

```bash
python -m src.speech2text_app
```

Open the address displayed in the terminal, upload an English recording, play a few seconds to check the file, and select **Submit**. The transcript appears in **Transcript**. This stage does not require IBM access.

To download the sample recording:

```bash
python -m src.simple_speech2text --download-only
```

The file `sample-meeting.wav` is saved in the project directory.

### Use the full assistant

After configuring your IBM access:

```bash
python -m src.speech_analyzer
```

You can also run `python -m src.app`. Open the displayed address, upload a recording, and select **Submit**. Review the minutes, then download the `.txt` file.

The default address is [http://127.0.0.1:5000](http://127.0.0.1:5000). The first request may take longer while the Whisper model downloads. Stop an application with **Ctrl+C** before starting another on the same port.

## Project structure

```text
lab2/
├── src/                 # Application and introductory demos
├── tests/               # Offline tests
├── docs/assets/         # Interface screenshot
├── .env.example         # Configuration template
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── README.md
├── lab-instructions.md
└── VALIDATION.md
```

## Lab steps and files

The Python scripts are grouped in `src/`. Run commands from the `lab2` directory using `python -m src.<module>`. Configuration and sample audio remain at the project root.

| Step | File | What you learn |
| --- | --- | --- |
| Explore the interface | `src/hello.py` | Connect a text input to a Python function. |
| Transcribe audio | `src/simple_speech2text.py` | Download the sample and print its transcript in the terminal. |
| Add an audio interface | `src/speech2text_app.py` | Upload a recording and display its transcript in Gradio. |
| Test IBM | `src/simple_llm.py` | Check the connection to the language model. |
| Clean, correct, and summarize | `src/speech_analyzer.py` | Combine the processing steps to produce meeting minutes. |
| Launch the full application | `src/app.py` | Start the same assistant through a short entry point. |
| Share audio functions | `src/audio_utils.py` | Validate files and reuse Whisper between requests. |

## Understand the results

The minutes contain a summary, key points, decisions, and action items. When an assignee or deadline was not mentioned, the output should state that it is missing rather than invent it.

Check names, numbers, and decisions against the recording. Quality depends on the audio and models; transcripts and summaries can contain errors. The introductory scripts use Whisper `tiny.en`, which supports English only; the full assistant defaults to the multilingual `medium` model.

## Further details

- [Lab instructions](lab-instructions.md): installation, detailed steps, exercises, and troubleshooting.
- [Validation record](VALIDATION.md): completed checks and validation still required.
- `tests/`: offline tests for the application logic.
