"""Step 3: run one short request against the configured IBM model."""

from .speech_analyzer import Settings, get_llm


# Check IBM access separately before running the full audio-to-minutes workflow.
def main() -> None:
    model = get_llm(Settings.from_env())
    print(model.invoke("How can I read a book effectively? Answer briefly."))


if __name__ == "__main__":
    main()
