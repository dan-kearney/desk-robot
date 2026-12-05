"""decisions.py without OPENAI_API_KEY: the questions go to the language model, and its JSON reply comes back shaped
like the Decisions API's answers. No network: the model's replies are made up."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from brain import config, decisions

Q = [decisions.predicate("on_phone", "Is the person using a phone?"),
     decisions.predicate("happened", "Is there a cat in the picture?")]


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class BackendTests(unittest.TestCase):
    def test_which_key_wins(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-x", "LLM_API_KEY": "k"}):
            self.assertEqual(decisions.backend(), "decisions")
            self.assertEqual(decisions.who(), "OpenAI")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "LLM_API_KEY": "k"}), \
                mock.patch.object(config, "LLM_BASE_URL", "https://api.anthropic.com/v1/"):
            self.assertEqual(decisions.backend(), "model")
            self.assertTrue(decisions.available())
            self.assertEqual(decisions.who(), "Anthropic")
            self.assertEqual(decisions.key_name(), "LLM_API_KEY")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "LLM_API_KEY": ""}):
            self.assertFalse(decisions.available())


class ModelAnswerTests(unittest.TestCase):
    def test_plain_json(self):
        a = decisions.model_answers('{"on_phone": 0.92, "happened": 0}', Q)
        self.assertEqual(decisions.probability(a, "on_phone"), 0.92)
        self.assertEqual(decisions.probability(a, "happened"), 0.0)

    def test_wrapped_in_words_or_a_code_block(self):
        a = decisions.model_answers('Here you go:\n```json\n{"on_phone": "0.3"}\n```', Q)
        self.assertEqual(decisions.probability(a, "on_phone"), 0.3)
        self.assertIsNone(decisions.probability(a, "happened"), "a question it skipped counts as no answer")

    def test_out_of_range_is_clamped(self):
        a = decisions.model_answers('{"on_phone": 7, "happened": -1}', Q)
        self.assertEqual(decisions.probability(a, "on_phone"), 1.0)
        self.assertEqual(decisions.probability(a, "happened"), 0.0)

    def test_nonsense_is_no_answer(self):
        for text in ("", None, "I can't see anything", '{"on_phone": "maybe"}', "[0.5]", '{"on_phone": true}',
                     '{"on_phone": NaN}', "{broken"):
            with self.subTest(text=text):
                self.assertIsNone(decisions.probability(decisions.model_answers(text, Q), "on_phone"))


class AskTests(unittest.TestCase):
    def test_ask_goes_to_the_chat_model_with_the_picture(self):
        create = mock.Mock(return_value=reply('{"happened": 0.85}'))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "LLM_API_KEY": "k"}), \
                mock.patch.object(decisions, "_get_model_client", return_value=client), \
                mock.patch.object(config, "DECISIONS_LLM_MODEL", ""), \
                mock.patch.object(config, "MODEL", "claude-haiku-5-5"):
            answers = decisions.ask([Q[1]], b"\xff\xd8jpeg")
        self.assertEqual(decisions.probability(answers, "happened"), 0.85)
        kw = create.call_args.kwargs
        self.assertEqual(kw["model"], "claude-haiku-5-5")
        parts = kw["messages"][1]["content"]
        self.assertIn("happened: Is there a cat in the picture?", parts[0]["text"])
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_decisions_api_when_there_is_an_openai_key(self):
        post = mock.Mock(return_value={"answers": [{"type": "predicate", "name": "happened", "probability": 0.4}]})
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-x", "LLM_API_KEY": "k"}), \
                mock.patch.object(decisions, "_get_client", return_value=SimpleNamespace(post=post)), \
                mock.patch.object(decisions, "_ask_model") as model:
            answers = decisions.ask([Q[1]], b"jpeg")
        model.assert_not_called()
        self.assertEqual(decisions.probability(answers, "happened"), 0.4)


if __name__ == "__main__":
    unittest.main()
