import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from src.audio_utils import UserFacingError, transcribe_audio, validate_audio
from src.speech_analyzer import (
    MINUTES_PROMPT,
    Settings,
    clean_transcript,
    generate_meeting,
    product_assistant,
    remove_non_ascii,
)


class MeetingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.audio = Path(self.directory.name) / "sample.wav"
        self.audio.write_bytes(b"controlled audio input")
        self.settings = Settings(api_key="example-key", project_id="example-project")

    def test_missing_or_empty_audio_is_rejected(self):
        for value in [None, str(self.audio.with_name("missing.wav"))]:
            with self.subTest(value=value), self.assertRaises(UserFacingError):
                validate_audio(value)
        self.audio.write_bytes(b"")
        with self.assertRaisesRegex(UserFacingError, "empty"):
            validate_audio(str(self.audio))

    def test_large_audio_is_rejected(self):
        self.audio.write_bytes(b"x" * (1024 * 1024 + 1))
        with self.assertRaisesRegex(UserFacingError, "smaller"):
            validate_audio(str(self.audio), max_audio_mb=1)

    def test_cleanup_preserves_accents_and_removes_control_characters(self):
        self.assertEqual(
            clean_transcript(" Réunion : José décide.\x00\u200b "), "Réunion : José décide."
        )
        self.assertEqual(remove_non_ascii("José"), "Jos")

    def test_personal_credentials_are_required(self):
        with self.assertRaisesRegex(UserFacingError, "WATSONX_APIKEY"):
            Settings().require_credentials()
        Settings(lab_mode=True, project_id="skills-network").require_credentials()
        self.assertNotIn("example-key", repr(self.settings))

    @patch("src.audio_utils.get_whisper_pipeline")
    def test_transcription_returns_plain_text(self, pipeline):
        pipeline.return_value.return_value = {"text": "  A meeting transcript.  "}
        result = transcribe_audio(str(self.audio), "test-model", 2)
        self.assertEqual(result, "A meeting transcript.")
        pipeline.assert_called_once_with("test-model")
        pipeline.return_value.assert_called_once_with(str(self.audio), batch_size=2)

    @patch("src.audio_utils.get_whisper_pipeline")
    def test_empty_transcription_is_rejected(self, pipeline):
        pipeline.return_value.return_value = {"text": " "}
        with self.assertRaisesRegex(UserFacingError, "No speech"):
            transcribe_audio(str(self.audio))

    @patch("src.speech_analyzer.get_chat_model")
    def test_correction_uses_system_and_user_roles(self, client):
        client.return_value.chat.return_value = {
            "choices": [{"message": {"content": "Réunion corrigée."}}]
        }
        result = product_assistant("Réunion brute.", self.settings)
        self.assertEqual(result, "Réunion corrigée.")
        messages = client.return_value.chat.call_args.kwargs["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[1]["content"], "Réunion brute.")

    @patch("src.speech_analyzer.get_chat_model")
    def test_empty_adjusted_transcript_is_rejected(self, client):
        client.return_value.chat.return_value = {"choices": [{"message": {"content": " "}}]}
        with self.assertRaisesRegex(UserFacingError, "empty adjusted"):
            product_assistant("Transcript", self.settings)

    @patch("src.speech_analyzer.get_chat_model")
    def test_truncated_correction_is_rejected(self, client):
        client.return_value.chat.return_value = {
            "choices": [{"finish_reason": "length", "message": {"content": "Partial transcript"}}]
        }
        with self.assertRaisesRegex(UserFacingError, "token limit"):
            product_assistant("Transcript", self.settings)

    def test_prompt_receives_text_without_a_nested_context_dictionary(self):
        prompts = []
        model = RunnableLambda(lambda prompt: prompts.append(prompt.to_string()) or "Minutes")
        self.assertEqual(
            (MINUTES_PROMPT | model).invoke({"context": "José will send the report."}), "Minutes"
        )
        self.assertIn("José will send the report.", prompts[0])
        self.assertNotIn("{'context':", prompts[0])
        self.assertIn("Not specified", prompts[0])

    @patch("src.speech_analyzer.get_chat_model")
    @patch("src.speech_analyzer.get_minutes_chain")
    @patch("src.speech_analyzer.product_assistant")
    @patch("src.speech_analyzer.transcribe_audio")
    def test_complete_flow_saves_utf8_with_unique_downloads(
        self, transcribe, correction, chain, chat
    ):
        transcribe.return_value = "Réunion avec José."
        correction.return_value = "Réunion corrigée avec José."
        chain.return_value.invoke.return_value = "## Décisions\nJosé envoie le rapport."
        text, path1 = generate_meeting(str(self.audio), self.settings)
        _, path2 = generate_meeting(str(self.audio), self.settings)
        self.assertNotEqual(path1, path2)
        self.assertEqual(Path(path1).read_text(encoding="utf-8"), text)
        chain.return_value.invoke.assert_called_with({"context": "Réunion corrigée avec José."})
        for name in [path1, path2]:
            Path(name).unlink()
            Path(name).parent.rmdir()

    @patch("src.speech_analyzer.get_chat_model")
    @patch("src.speech_analyzer.get_minutes_chain")
    @patch("src.speech_analyzer.transcribe_audio")
    def test_long_transcript_is_rejected_before_correction(self, transcribe, chain, chat):
        transcribe.return_value = "a" * 24001
        with self.assertRaisesRegex(UserFacingError, "too long"):
            generate_meeting(str(self.audio), self.settings)

    @patch("src.speech_analyzer.get_chat_model")
    @patch("src.speech_analyzer.get_minutes_chain")
    @patch("src.speech_analyzer.product_assistant")
    @patch("src.speech_analyzer.transcribe_audio")
    def test_empty_minutes_are_not_saved(self, transcribe, correction, chain, chat):
        transcribe.return_value = "Transcript"
        correction.return_value = "Adjusted transcript"
        chain.return_value.invoke.return_value = " "
        with self.assertRaisesRegex(UserFacingError, "empty meeting minutes"):
            generate_meeting(str(self.audio), self.settings)
