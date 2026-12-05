"""A plain head command ("look left", "turn your head down") makes `look` the reply's first step, so the model can't
just say it turned. No network: the model is faked."""

import unittest
from types import SimpleNamespace

import openai

from brain import thinking
from brain.thinking import head_command

MOVES = ["Look left.", "Dan: Hey Rocky, look left", "turn your head down", "Look up.", "look a little more up",
         "Turn to the right please", "look up at the ceiling", "head right", "move your head to the left",
         "Look straight ahead", "look down at my hands", "Rocky, turn left and tell me what you see", "look up a bit"]
NOT_MOVES = ["look up spiders for me", "look up how to solder", "what do you see", "look at the door", "look around",
             "can you look up the weather", "where is Spider-Man", "look up the word amaze", "look up a word",
             "turn up the volume", "turn down the music"]


class PhraseTests(unittest.TestCase):
    def test_head_commands(self):
        for q in MOVES:
            with self.subTest(q=q):
                self.assertTrue(head_command(q))

    def test_not_head_commands(self):
        for q in NOT_MOVES:
            with self.subTest(q=q):
                self.assertFalse(head_command(q))


def chunk(content=None, tool=None, finish=None):
    calls = None
    if tool:
        calls = [SimpleNamespace(index=0, id="call_1", function=SimpleNamespace(name=tool[0], arguments=tool[1]))]
    delta = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


class FakeStream(list):
    def close(self):
        pass


class ForcedLookTests(unittest.TestCase):
    def brain(self, rounds):
        seen = []

        def create(**kw):
            seen.append(kw.get("tool_choice"))
            return FakeStream(rounds[len(seen) - 1])

        b = thinking.RobotBrain({"look": lambda a: ("head turned left", None, True)})
        b.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return b, seen

    def test_a_head_command_forces_look_on_the_first_step_only(self):
        b, seen = self.brain([
            [chunk(tool=("look", '{"direction": "left", "see": false}'), finish="tool_calls")],
            [chunk("[neutral] Turned left, Dan."), chunk(finish="stop")],
        ])
        said = list(b.reply("Dan: Look left."))
        self.assertEqual(seen[0], {"type": "function", "function": {"name": "look"}})
        self.assertIs(seen[1], openai.NOT_GIVEN, "after the look he talks freely")
        self.assertEqual(said, ["Turned left, Dan."])

    def test_anything_else_is_left_to_the_model(self):
        b, seen = self.brain([[chunk("[happy] Amaze."), chunk(finish="stop")]])
        list(b.reply("Dan: What is a weekend?"))
        self.assertIs(seen[0], openai.NOT_GIVEN)


if __name__ == "__main__":
    unittest.main()
