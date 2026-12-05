"""Talking over Rocky: the virtual robot takes his own voice out of the mic (echo cancelling, faked here) and stops
when told; the brain knows how far he got, remembers only that much, tells the model he was interrupted, and
ignores his own voice if the canceller lets some through. No sound devices, network or model."""

import time
import unittest
from types import SimpleNamespace
from unittest import mock

import virtual_robot as vr
from brain import config, main, thinking


class FakeAPM:
    def __init__(self):
        self.calls = []

    def process_reverse_stream(self, f):
        self.calls.append(("far", bytes(f._data)))

    def process_stream(self, f):
        self.calls.append(("near", bytes(f._data)))
        f._data[:] = b"\x00" * len(f._data)      # "cancelled"

    def set_stream_delay_ms(self, ms):
        pass


def Frame(data, rate, ch, n):
    assert (rate, ch, n, len(data)) == (16000, 1, 160, 320)
    return SimpleNamespace(_data=data)


class EchoCancellerTests(unittest.TestCase):
    def test_far_end_goes_in_before_the_mic_in_10_ms_frames(self):
        apm = FakeAPM()
        ec = vr.EchoCanceller(60, apm=apm, frame=Frame)
        ec.played(b"\x01" * 500)                 # 1.5 frames played
        out = ec.heard(b"\x02" * 960)            # a 30 ms mic frame
        self.assertEqual(len(out), 960)
        self.assertEqual([k for k, _ in apm.calls], ["far", "near", "near", "near"])
        self.assertEqual(out, b"\x00" * 960)
        ec.played(b"\x01" * 140)                 # the half frame left over, completed
        ec.heard(b"\x02" * 960)
        self.assertEqual([k for k, _ in apm.calls][4], "far")

    def test_odd_mic_sizes_carry_over(self):
        ec = vr.EchoCanceller(60, apm=FakeAPM(), frame=Frame)
        got = sum(len(ec.heard(b"\x02" * 400)) for _ in range(4))
        self.assertEqual(got, 1600 - 1600 % 320, "whole 10 ms frames; the rest waits for the next mic frame")


class SpeakerStopTests(unittest.TestCase):
    def test_stop_drops_audio_still_on_its_way(self):
        import threading
        sp = vr.Speaker.__new__(vr.Speaker)
        sp.lock, sp.buf, sp.ended, sp.dropping = threading.Lock(), bytearray(), True, False
        sp.begin()
        sp.audio(b"\x01" * 100)
        sp.stop()
        sp.audio(b"\x01" * 100)
        self.assertEqual(len(sp.buf), 0)
        sp.begin()
        sp.audio(b"\x01" * 100)
        self.assertEqual(len(sp.buf), 100, "the next reply plays")


class SaidTests(unittest.TestCase):
    def test_words_played_so_far(self):
        t = main.SpeechTrack()
        t.begin("Hello Dan.")
        t.voiced(b"\x00" * 32000)                # 1 s
        t.end()
        t.begin("One two three four.")
        t.voiced(b"\x00" * 64000)                # 2 s
        t.end()
        t.play_from(0, time.time() - 2.0, 96000)  # 2 s in: half of the second sentence
        self.assertEqual(t.said(), "Hello Dan. One two")


def fake_brain(sentences):
    b = thinking.RobotBrain({})
    seen = []

    def create(**kw):
        seen.append(kw["messages"])
        from tests.test_head_command import FakeStream, chunk
        return FakeStream([chunk(x) for x in sentences] + [chunk(finish="stop")])
    b.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return b, seen


class CutOffTests(unittest.TestCase):
    def test_cut_while_still_writing_keeps_what_was_said(self):
        b, seen = fake_brain(["[happy] One thing. ", "Second thing. ", "Third thing."])
        gen = b.reply("Dan: tell me three things")
        next(gen)
        b.cut_off("One")
        gen.close()
        self.assertEqual(b.history[-1], {"role": "assistant", "content": "[happy] One"})
        self.assertEqual(b.history[-2]["role"], "user", "the question stays")
        list(b.reply("Dan: wait, what?"))
        first = seen[-1][-1]["content"][0]["text"]
        self.assertIn("talked over you", first)
        self.assertIn('"One"', first)
        list(b.reply("Dan: and now?"))
        self.assertNotIn("talked over you", seen[-1][-1]["content"][0]["text"], "said once")

    def test_cut_after_the_reply_was_written(self):
        b, _ = fake_brain(["[happy] One thing. ", "Second thing."])
        list(b.reply("Dan: tell me"))
        b.cut_off("One thing.")
        self.assertEqual(b.history[-1]["content"], "[happy] One thing.")

    def test_a_plain_abandon_still_forgets(self):
        b, _ = fake_brain(["[happy] One thing. ", "Second."])
        gen = b.reply("Dan: tell me")
        next(gen)
        gen.close()
        self.assertEqual(b.history, [])


class OwnVoiceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, main, "voice_windows", main.voice_windows)
        self.addCleanup(setattr, main, "barged_turns", main.barged_turns)
        main.voice_windows = [[100.0, 105.0]]
        main.barged_turns = [(102.0, "Amaze. The servo pulls two amps on stall.")]

    def test_a_turn_inside_his_voice_is_him(self):
        self.assertTrue(main.his_own_voice(101.0))
        self.assertFalse(main.his_own_voice(106.0))

    def test_the_turn_that_stopped_him_is_you(self):
        self.assertFalse(main.his_own_voice(102.0))
        self.assertFalse(main.echo_of_him(102.0, "Hang on, which servo?"))

    def test_unless_it_was_his_own_words(self):
        self.assertTrue(main.echo_of_him(102.0, "the servo pulls two amps"))


class WhenTests(unittest.TestCase):
    def test_only_with_an_echo_cancelling_robot_heard_through_its_mic(self):
        ears = SimpleNamespace(source="robot")
        with mock.patch.multiple(main, robot_aec=True, robot_socket=object(), speaker_out="robot", ears=ears), \
                mock.patch.object(config, "BARGE_IN", True):
            self.assertTrue(main.can_talk_over())
            with mock.patch.object(main, "robot_aec", False):
                self.assertFalse(main.can_talk_over())
            ears.source = "mac"
            self.assertFalse(main.can_talk_over())


if __name__ == "__main__":
    unittest.main()
