"""Looking for something (brain/search.py): the order it looks in, stopping when it's found, coming back to the
middle when it isn't, and stopping when told. No camera, robot or network: all faked."""

import asyncio
import unittest
from unittest import mock

from brain import config, search
from brain.thinking import forced_ability


class FakeTracker:
    def __init__(self):
        self.pan = self.tilt = 0.0
        self.face = None
        self.tracking = False
        self.enabled = True

    def note_pose(self, pan=None, tilt=None):
        if pan is not None:
            self.pan = pan
        if tilt is not None:
            self.tilt = tilt

    def arrival_in(self):
        return 0.0


FAST = {"SEARCH_PANS": [-45.0, -90.0, 45.0, 90.0], "SEARCH_TILT": 10.0, "SEARCH_DWELL_S": 0.3,
        "SEARCH_SETTLE_S": 0.0, "SEARCH_YES_PROB": 0.7}


class SearchTests(unittest.TestCase):
    def setUp(self):
        for k, v in FAST.items():
            p = mock.patch.object(config, k, v)
            p.start()
            self.addCleanup(p.stop)

    def finder(self, tracker, seen_at_pan=None, face_at_pan=None):
        """A search whose picture shows the thing (or a face) only with the head at that pan."""
        sent, asked = [], []

        async def send(msg):
            sent.append(msg)
            if face_at_pan is not None and msg["type"] == "pan":
                tracker.face = (1, 2, 3, 4) if msg["deg"] == face_at_pan else None

        def decide(question, jpeg):
            asked.append(tracker.pan)
            return 0.95 if tracker.pan == seen_at_pan else 0.05

        async def no_wait(_s):
            await asyncio.sleep(0)

        async def picture():
            return b"jpeg"

        f = search.Search(send, tracker, decide=decide, picture=picture, sleep=no_wait)
        said = []

        async def react(outcome, thing):
            said.append((outcome, thing))
        f.react = react
        return f, sent, asked, said

    def run_search(self, f, thing, question):
        async def go():
            with mock.patch("builtins.print"):
                return await f._go(f.run, question)
        f.run += 1
        f.active, f.thing = True, thing
        return asyncio.run(go())

    def test_a_thing_found_on_the_way_round(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t, seen_at_pan=45.0)
        self.assertEqual(self.run_search(f, "the cat", "Is there a cat?"), "found")
        self.assertEqual(asked, [0.0, -45.0, -90.0, 45.0], "here first, then the left, then the right, and stop")
        self.assertEqual((t.pan, t.tilt), (45.0, 10.0), "the head stays where it found it")
        self.assertEqual(said, [("found", "the cat")])

    def test_already_in_view(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t, seen_at_pan=0.0)
        self.assertEqual(self.run_search(f, "the cat", "Is there a cat?"), "found")
        self.assertEqual(sent, [], "no need to move")

    def test_nothing_anywhere_comes_back_to_the_middle(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t)
        self.assertEqual(self.run_search(f, "my keys", "Are there keys?"), "nothing")
        self.assertEqual(len(asked), 5)
        self.assertEqual((t.pan, t.tilt), (0.0, 0.0))
        self.assertEqual(said, [("nothing", "my keys")])

    def test_turned_right_already_looks_right_first(self):
        t = FakeTracker()
        t.pan = 30.0
        f, sent, asked, said = self.finder(t)
        self.run_search(f, "the cat", "Is there a cat?")
        self.assertEqual(asked[1:3], [45.0, 90.0])

    def test_you_by_your_face(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t, face_at_pan=-90.0)
        self.assertEqual(self.run_search(f, "Dan", None), "found")
        self.assertEqual(asked, [], "no pictures sent anywhere: the face detector is enough")
        self.assertEqual(t.pan, -90.0)
        self.assertEqual(said, [("found", "Dan")])

    def test_you_in_view_already_says_nothing(self):
        t = FakeTracker()
        t.face = (1, 2, 3, 4)
        f, sent, asked, said = self.finder(t)
        self.assertEqual(self.run_search(f, "Dan", None), "there")
        self.assertEqual((sent, said), ([], []))

    def test_tracking_off_stops_a_search_for_you(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t)
        orig = f._go_to

        async def go_to(run, pan, tilt):
            if pan == -90.0:
                t.enabled = False         # "stop tracking", a look, sleep...
            return await orig(run, pan, tilt)
        f._go_to = go_to
        self.assertEqual(self.run_search(f, "Dan", None), "stopped")
        self.assertEqual(said, [])

    def test_stop_ends_a_search_for_a_thing(self):
        t = FakeTracker()
        f, sent, asked, said = self.finder(t)
        real_decide = f.decide

        def decide(question, jpeg):
            if len(asked) == 2:
                f.stop()
            return real_decide(question, jpeg)
        f.decide = decide
        with mock.patch("builtins.print"):
            self.assertEqual(self.run_search(f, "the cat", "Is there a cat?"), "stopped")
        self.assertEqual(said, [])


class ForcedTests(unittest.TestCase):
    def test_look_for_starts_with_the_search(self):
        for q in ("Look for the cat", "Rocky, look around for my keys", "look for me", "can you look for Spider-Man"):
            with self.subTest(q=q):
                self.assertEqual(forced_ability(q), "look_for")

    def test_others(self):
        self.assertEqual(forced_ability("look left"), "look")
        for q in ("I look forward to it", "look up spiders", "what do you see"):
            with self.subTest(q=q):
                self.assertIsNone(forced_ability(q))


if __name__ == "__main__":
    unittest.main()
