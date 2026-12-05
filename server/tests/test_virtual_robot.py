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
from brain import config
from brain.eyes import rotate_jpeg


def test_picture() -> np.ndarray:
    """A 1280x720 picture whose corners can be told apart: red top-left, green top-right, blue bottom-left."""
    img = np.full((720, 1280, 3), 128, np.uint8)
    img[:120, :120] = (0, 0, 255)          # BGR red
    img[:120, -120:] = (0, 255, 0)         # green
    img[-120:, :120] = (255, 0, 0)         # blue
    return img


def fake_camera(img: np.ndarray, rotate: int, mirror: bool, neck=None, window: float = 0.75) -> vr.Camera:
    cam = vr.Camera.__new__(vr.Camera)       # no webcam: skip __init__
    cam.neck, cam.window = neck, window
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


def dot_scene() -> np.ndarray:
    """A 1920x1080 webcam picture: grey, with one white dot in the middle."""
    img = np.full((1080, 1920, 3), 90, np.uint8)
    cv2.circle(img, (960, 540), 12, (255, 255, 255), -1)
    return img


def dot_in_brains_view(cam: vr.Camera) -> tuple[float, float]:
    """Where the dot is in the upright picture the brain makes of the virtual robot's frame."""
    sent = cam.jpeg((640, 480), 95)
    seen = cv2.imdecode(np.frombuffer(rotate_jpeg(sent, cam.rotate, cam.mirror), np.uint8), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(seen > 200)
    return float(xs.mean()), float(ys.mean())


class StillNeck:
    """A neck that's already where it was told to be."""
    def __init__(self, pan=0.0, tilt=0.0):
        self.pan, self.tilt = pan, tilt

    def pose(self):
        return self.pan, self.tilt


class HeadTests(unittest.TestCase):
    def test_turning_moves_the_room_the_way_the_real_head_does(self):
        # config.py's check for a real head: pan 15 shifts the room LEFT in the picture, tilt 15 shifts it DOWN.
        for rotate, mirror in ((270, True), (0, False), (90, True)):
            with self.subTest(rotate=rotate, mirror=mirror):
                neck = StillNeck()
                cam = fake_camera(dot_scene(), rotate, mirror, neck)
                x0, y0 = dot_in_brains_view(cam)
                neck.pan = 15
                x1, y1 = dot_in_brains_view(cam)
                neck.pan, neck.tilt = 0, 15
                x2, y2 = dot_in_brains_view(cam)
                self.assertLess(x1, x0 - 20, "pan right: the room moves left")
                self.assertAlmostEqual(y1, y0, delta=2)
                self.assertGreater(y2, y0 + 20, "tilt up: the room moves down")
                self.assertAlmostEqual(x2, x0, delta=2)

    def test_a_degree_moves_as_far_as_on_the_real_robot(self):
        # The tracker turns a face's place in the picture into head degrees with TRACK_HFOV/VFOV: the window has to
        # move by the same rule, or tracking overshoots or crawls.
        neck = StillNeck()
        cam = fake_camera(dot_scene(), 270, True, neck)
        fov_x, fov_y = cam.fovs()                  # (92, 104) with the camera on its side
        x0, y0 = dot_in_brains_view(cam)
        neck.pan = 10
        x1, _ = dot_in_brains_view(cam)
        neck.pan, neck.tilt = 0, 8
        _, y2 = dot_in_brains_view(cam)
        self.assertAlmostEqual(x0 - x1, 10 * 480 / fov_x, delta=3)     # the brain's picture is 480 wide
        self.assertAlmostEqual(y2 - y0, 8 * 640 / fov_y, delta=3)      # and 640 high

    def test_past_the_webcams_edge_the_picture_stops(self):
        neck = StillNeck()
        cam = fake_camera(dot_scene(), 270, True, neck)
        reach_pan, reach_tilt = cam.reach(1920, 1080, 3 / 4)
        self.assertGreater(reach_pan, 60, "most of the neck's turn fits in a 16:9 webcam")
        for axis, reach in (("pan", reach_pan), ("tilt", reach_tilt)):
            with self.subTest(axis=axis):
                setattr(neck, axis, reach + 5)
                at_edge = cam._look(dot_scene(), 3 / 4)
                setattr(neck, axis, reach + 50)
                beyond = cam._look(dot_scene(), 3 / 4)
                setattr(neck, axis, 0)
                self.assertTrue(np.array_equal(at_edge, beyond), "past the edge the picture stays put")

    def test_the_neck_moves_at_the_real_speed_and_stops_at_its_limits(self):
        clock = [1000.0]
        with mock.patch("time.time", lambda: clock[0]):
            neck = vr.Neck()
            neck.move("pan", 60)
            self.assertAlmostEqual(neck.pose()[0], 0.0, delta=0.5, msg="it doesn't jump there")
            clock[0] += 0.2
            mid = neck.pose()[0]
            self.assertTrue(0 < mid < 60, mid)
            clock[0] += 2.0
            self.assertAlmostEqual(neck.pose()[0], 60.0, delta=0.1)
            neck.move("pan", 500)
            neck.move("tilt", -500)
            clock[0] += 5.0
            self.assertEqual(neck.pose(), (config.TRACK_PAN_LIMIT, config.TRACK_TILT_MIN))
            neck.speed("pan", 450, 4000)            # a dance: faster
            neck.move("pan", 0)
            clock[0] += 0.3
            self.assertLess(neck.pose()[0], 5.0)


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
                self.dropping, self.echo = False, None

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
            robot = vr.VirtualRobot(f"ws://127.0.0.1:{port}", fake_camera(test_picture(), 270, True), aec=False)
            with mock.patch.dict(os.environ, {"ROBOT_TOKEN": "a-test-token-0123456789"}), \
                    mock.patch.object(vr, "Speaker", FakeSpeaker):
                task = asyncio.create_task(robot.run())
                try:
                    await asyncio.wait_for(finished.wait(), 10)
                finally:
                    task.cancel()

        self.assertEqual(got["hello"]["type"], "hello")
        self.assertEqual(got["hello"]["token"], "a-test-token-0123456789")
        self.assertIs(got["hello"]["aec"], False, "no echo cancelling: the brain mutes the mic while he talks")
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
            robot = vr.VirtualRobot(f"ws://127.0.0.1:{port}", fake_camera(test_picture(), 270, True), aec=False)
            with mock.patch.dict(os.environ, {"ROBOT_TOKEN": "a-test-token-0123456789"}), \
                    mock.patch.object(vr, "Speaker", mock.Mock()), mock.patch.object(vr, "log"):
                with self.assertRaises(SystemExit):
                    await asyncio.wait_for(robot.run(), 5)


if __name__ == "__main__":
    unittest.main()
