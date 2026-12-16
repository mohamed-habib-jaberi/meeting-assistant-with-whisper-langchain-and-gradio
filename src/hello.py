"""Step 1: a minimal Gradio text interface."""

import gradio as gr


# Return a greeting so the first demo can be checked without loading any AI models.
def greet(name: str) -> str:
    return "Hello " + name.strip() + "!"


# Launch the introductory interface on the port used throughout the instructions.
def main() -> None:
    gr.Interface(fn=greet, inputs="text", outputs="text", title="Hello Gradio").launch(
        server_name="127.0.0.1", server_port=5000, share=False
    )


if __name__ == "__main__":
    main()
