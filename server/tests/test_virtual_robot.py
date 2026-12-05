"""The virtual robot (virtual_robot.py): its pictures come out upright after the brain's turn, and it speaks the
robot's side of the protocol to a stand-in brain. No webcam, microphone or speaker: those are faked."""

import asyncio
import json
import os
import unittest
from unittest import mock

import cv2
import numpy as np
import websockets

import virtual_robot as vr
from brain.eyes import rotate_jpeg


def test_picture() -> np.ndarray:
    """A 1280x720 picture whose corners can be told apart: red top-left, green top-right, blue bottom-left."""
    img = np.full((720, 1280, 3), 128, np.uint8)
    img[:120, :120] = (0, 0, 255)          # BGR red
    img[:120, -120:] = (0, 255, 0)         # green
    img[-120:, :120] = (255, 0, 0)         # blue
    return img


def fake_camera(img: np.ndarray, rotate: int, mirror: bool) -> vr.Camera:
    cam = vr.Camera.__new__(vr.Camera)       # no webcam: skip __init__
    cam.lock = mock.MagicMock()
    cam.latest = img
    cam.rotate, cam.mirror = rotate, mirror
    cam._settings_at = float("inf")          # don't read settings.json
    cam._refresh_turn = lambda: None
    return cam


def colour_at(img: np.ndarray, x: float, y: float) -> str:
    h, w = img.shape[:2]
    b, g, r = img[int(y * (h - 1)), int(x * (w - 1))]
    return "red" if r > 200 and g < 80 else "green" if g > 200 and r < 80 else "blue" if b > 200 and r < 80 else "grey"


class PictureTests(unittest.TestCase):
    def test_upright_after_the_brains_turn(self):
        src = test_picture()
        for rotate in (0, 90, 180, 270):
            for mirror in (False, True):
                with self.subTest(rotate=rotate, mirror=mirror):
                    sent = fake_camera(src, rotate, mirror).jpeg((640, 480), 95)
                    raw = cv2.imdecode(np.frombuffer(sent, np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(raw.shape[:2], (480, 640), "sent in the sensor's own landscape shape")
                    seen = cv2.imdecode(np.frombuffer(rotate_jpeg(sent, rotate, mirror), np.uint8),
                                        cv2.IMREAD_COLOR)
                    # The brain sees the robot's shape: portrait when the camera is on its side.
                    self.assertEqual(seen.shape[:2], (640, 480) if rotate in (90, 270) else (480, 640))

    def test_left_and_top_stay_put(self):
        src = np.full((720, 1280, 3), 128, np.uint8)
        src[:, 600:640] = (0, 0, 255)         # a red stripe just left of the middle
        src[200:240, :] = (255, 0, 0)         # a blue band in the top half
        for rotate in (0, 90, 180, 270):
            for mirror in (False, True):
                with self.subTest(rotate=rotate, mirror=mirror):
                    sent = fake_camera(src, rotate, mirror).jpeg((640, 480), 95)
                    seen = cv2.imdecode(np.frombuffer(rotate_jpeg(sent, rotate, mirror), np.uint8),
                                        cv2.IMREAD_COLOR)
                    h, w = seen.shape[:2]
                    reds = np.where((seen[h // 2, :, 2] > 200) & (seen[h // 2, :, 1] < 80))[0]
                    blues = np.where((seen[:, 5, 0] > 200) & (seen[:, 5, 2] < 80))[0]
                    self.assertTrue(len(reds) and reds.mean() < w / 2, "the red stripe stays left of the middle")
                    self.assertTrue(len(blues) and blues.mean() < h / 2, "the blue band stays in the top half")


class ProtocolTests(unittest.TestCase):
    def test_hello_stream_snapshot_and_speech(self):
        asyncio.run(self._talk())

    async def _talk(self):
        got: dict = {"hello": None, "frames": 0, "stills": 0, "spoken": 0}
        finished = asyncio.Event()

        async def brain(ws):
            got["hello"] = json.loads(await ws.recv())
            await ws.send(json.dumps({"type": "stream", "on": True, "fps": 20, "size": "vga"}))
            await ws.send(json.dumps({"type": "snapshot", "size": "xga"}))
            await ws.send(json.dumps({"type": "speak_begin", "bytes": 0}))
            await ws.send(b"\x01" + b"\x00\x00" * 1600)    # 100 ms of silence
            await ws.send(json.dumps({"type": "speak_end"}))
            async for m in ws:
                if isinstance(m, bytes):
                    if m[:1] == b"\x02":
                        got["frames"] += 1
                    elif m[:1] == b"\x03":
                        got["stills"] += 1
                        img = cv2.imdecode(np.frombuffer(m[1:], np.uint8), cv2.IMREAD_COLOR)
                        got["still_shape"] = img.shape[:2]
                elif json.loads(m).get("type") == "speak_done":
                    got["spoken"] += 1
                if got["frames"] >= 3 and got["stills"] and got["spoken"]:
                    finished.set()
                    return

        played = bytearray()

        class FakeSpeaker(vr.Speaker):
            def __init__(self, on_done, device=None):   # no sound device: play on a timer instead
                self.on_done, self.lock, self.buf, self.ended, self.volume = on_done, mock.MagicMock(), bytearray(), True, 1.0

                async def drain():
                    while True:
                        await asyncio.sleep(0.01)
                        out = bytearray(320)
                        self._play(out, 160, None, None)
                        played.extend(out)
                asyncio.get_running_loop().create_task(drain())

            def _play(self, out, frames, _t, _s):
                want = frames * 2
                chunk = bytes(self.buf[:want]); del self.buf[:want]
                done = self.ended and not self.buf and chunk
                out[:len(chunk)] = chunk
                if done:
                    self.on_done()

        async with websockets.serve(brain, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            robot = vr.VirtualRobot(f"ws://127.0.0.1:{port}", fake_camera(test_picture(), 270, True))
            with mock.patch.dict(os.environ, {"ROBOT_TOKEN": "a-test-token-0123456789"}), \
                    mock.patch.object(vr, "Speaker", FakeSpeaker):
                task = asyncio.create_task(robot.run())
                try:
                    await asyncio.wait_for(finished.wait(), 10)
                finally:
                    task.cancel()

        self.assertEqual(got["hello"]["type"], "hello")
        self.assertEqual(got["hello"]["token"], "a-test-token-0123456789")
        self.assertEqual(got["still_shape"], (768, 1024), "the still at the size asked for, in the sensor's shape")
        self.assertEqual(got["spoken"], 1, "speak_done once, after the reply played out")
        self.assertGreaterEqual(len(played), 3200)

    def test_stops_when_another_robot_takes_over(self):
        asyncio.run(self._replaced())

    async def _replaced(self):
        async def brain(ws):
            await ws.recv()
            await ws.close(1012)

        async with websockets.serve(brain, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            robot = vr.VirtualRobot(f"ws://127.0.0.1:{port}", fake_camera(test_picture(), 270, True))
            with mock.patch.dict(os.environ, {"ROBOT_TOKEN": "a-test-token-0123456789"}), \
                    mock.patch.object(vr, "Speaker", mock.Mock()), mock.patch.object(vr, "log"):
                with self.assertRaises(SystemExit):
                    await asyncio.wait_for(robot.run(), 5)


if __name__ == "__main__":
    unittest.main()
