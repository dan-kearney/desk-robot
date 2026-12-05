"""A virtual robot: your computer's webcam, microphone and speakers standing in for the real one.

    cd server
    .venv/bin/python virtual_robot.py            # with the brain running (launcher.py, or python -m brain.main)

It connects to the brain the way the robot does (docs/protocol.md): the same hello with ROBOT_TOKEN from
server/.env, camera JPEGs while the brain asks for them, a sharp still for each `snapshot`, the microphone while
`mic` is on, and Rocky's voice played on this computer, answered with `speak_done` once it has played out. The
brain can't tell it from the real robot, so it runs exactly the code it runs for the robot.

Stage 1 of the virtual robot: there is no head and no face yet. Head moves, emotions and drawings are printed, not
shown. `look` succeeds but the picture doesn't change, so face tracking just pushes the head to its limit.

The camera picture: the real camera sits on its side in the head, and the brain turns every frame upright
(camera rotation in the dashboard's Settings, CAMERA_MIRROR in brain/config.py). This sends the webcam picture
turned the opposite way, so after the brain's turn it comes out upright, in the robot's own portrait shape. Leave
the dashboard's camera rotation as it is.

Options: --camera N (which webcam, default 0), --mic NAME and --speaker NAME (part of a device's name; the mic
defaults to MIC_DEVICE in server/.env, else the system's), --url ws://host:port (default ws://127.0.0.1:8765), --list
(the webcams and audio devices it can see). On a Mac with the lid closed the built-in mic is off: pick another.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time

import cv2
import numpy as np
import sounddevice as sd
import websockets

from brain import config, settings   # config loads server/.env (ROBOT_TOKEN) into the environment

RATE = 16_000                  # the robot's audio, both ways: 16 kHz mono signed 16-bit little-endian
MIC_FRAME = 480                # 30 ms per mic frame, as the robot sends it
STREAM_SIZES = {"qvga": (320, 240), "vga": (640, 480)}
SNAPSHOT_SIZES = {"vga": (640, 480), "svga": (800, 600), "xga": (1024, 768), "sxga": (1280, 1024),
                  "uxga": (1600, 1200)}
# Turning a picture clockwise by this many degrees, with OpenCV.
_TURN = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def log(text: str) -> None:
    print(f"[virtual robot] {text}", flush=True)


def audio_device(name: str | None, kind: str) -> int | None:
    """The input or output device whose name contains `name` (any case), or None for the system default."""
    if not name:
        return None
    channels = "max_input_channels" if kind == "input" else "max_output_channels"
    found = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d[channels] > 0]
    for i, n in found:
        if name.lower() in n.lower():
            return i
    raise SystemExit(f"no {kind} device called {name!r}; there are: " + ", ".join(n for _, n in found))


# ── The camera ──────────────────────────────────────────────────────────────────────────────────────────────────────

class Camera:
    """The webcam, read on its own thread so a slow camera never holds up the connection. Pictures come out shaped
    and turned like the real robot's sensor, so the brain's own turn makes them upright."""

    def __init__(self, index: int) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"can't open webcam {index} (on a Mac: System Settings > Privacy & Security > Camera, "
                             "let your terminal use it; --list shows the webcams)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.lock = threading.Lock()
        self.latest: np.ndarray | None = None
        self.rotate, self.mirror = 270, True
        self._settings_at = 0.0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            ok, img = self.cap.read()
            if ok:
                with self.lock:
                    self.latest = img
            else:
                time.sleep(0.05)

    def _refresh_turn(self) -> None:
        """The brain's camera rotation can change in the dashboard while both run: read it again now and then."""
        if time.monotonic() - self._settings_at < 2.0:
            return
        self._settings_at = time.monotonic()
        try:
            self.rotate = int(settings.load()["rocky"]["camera_rotate"]) % 360
        except Exception:
            self.rotate = int(config.CAMERA_ROTATE) % 360
        self.mirror = bool(config.CAMERA_MIRROR)

    def jpeg(self, size: tuple[int, int], quality: int = 80) -> bytes | None:
        """The newest webcam picture as the robot's sensor would send it at `size` (width, height, landscape)."""
        with self.lock:
            img = self.latest
        if img is None:
            return None
        self._refresh_turn()
        w, h = size
        # What the brain shows after its turn: the sensor's shape, on its side when the turn is a quarter.
        out_w, out_h = (h, w) if self.rotate in (90, 270) else (w, h)
        img = _crop_to(img, out_w / out_h)
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        # Undo what the brain will do (turn clockwise, then mirror): mirror first, then turn the other way.
        if self.mirror:
            img = cv2.flip(img, 1)
        back = (360 - self.rotate) % 360
        if back:
            img = cv2.rotate(img, _TURN[back])
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None


def _crop_to(img: np.ndarray, aspect: float) -> np.ndarray:
    """The middle of the picture at this width/height ratio."""
    h, w = img.shape[:2]
    if w / h > aspect:
        cw = int(round(h * aspect))
        x = (w - cw) // 2
        return img[:, x:x + cw]
    ch = int(round(w / aspect))
    y = (h - ch) // 2
    return img[y:y + ch]


# ── The speaker ─────────────────────────────────────────────────────────────────────────────────────────────────────

class Speaker:
    """Plays Rocky's voice as it arrives, and says when a reply has played out (the brain keeps the mic muted until
    then, so he doesn't hear himself)."""

    def __init__(self, on_done, device: int | None = None) -> None:
        self.on_done = on_done            # called from the audio thread when a reply has played out
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.ended = True                 # speak_end seen for the current reply
        self.volume = 0.7
        self.stream = sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16", callback=self._play,
                                         device=device)
        self.stream.start()

    def begin(self) -> None:
        with self.lock:
            self.buf.clear()
            self.ended = False

    def audio(self, pcm: bytes) -> None:
        with self.lock:
            self.buf += pcm

    def end(self) -> None:
        with self.lock:
            self.ended = True

    def _play(self, out, frames, _time, _status) -> None:
        want = frames * 2
        done = False
        with self.lock:
            chunk = bytes(self.buf[:want])
            del self.buf[:want]
            if self.ended and not self.buf and chunk:
                done = True               # this was the last of it
        if chunk and self.volume != 1.0:
            samples = np.frombuffer(chunk, np.int16).astype(np.float32) * self.volume
            chunk = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
        out[:len(chunk)] = chunk
        out[len(chunk):] = b"\x00" * (want - len(chunk))
        if done:
            self.on_done()


# ── The robot ───────────────────────────────────────────────────────────────────────────────────────────────────────

class VirtualRobot:
    def __init__(self, url: str, camera: Camera, mic: int | None = None, speaker: int | None = None) -> None:
        self.url = url
        self.mic_device, self.speaker_device = mic, speaker
        self.camera = camera
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ws = None
        self.streaming = False
        self.fps = 10.0
        self.size = STREAM_SIZES["qvga"]
        self.mic_on = False
        self.mic: sd.RawInputStream | None = None
        self.speaker: Speaker | None = None
        self.started = time.monotonic()
        self.links = 0
        self.close_code: int | None = None

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.speaker = Speaker(lambda: self.loop.call_soon_threadsafe(self._spoken), self.speaker_device)
        while True:
            self.close_code = None
            try:
                await self._connect()
            except websockets.ConnectionClosed:
                pass                      # _connect has said why
            except (OSError, websockets.InvalidHandshake) as e:
                log(f"no brain at {self.url} ({e.__class__.__name__}); trying again in 3 s")
            self._stop_mic()
            self.streaming = False
            if self.close_code in (1008, 1012):
                # 1008: the token is wrong, and trying again won't fix it. 1012: another robot from this computer
                # (a second virtual robot, most likely) took over: going back would just knock it off in turn.
                raise SystemExit(1)
            await asyncio.sleep(3)

    async def _connect(self) -> None:
        token = os.environ.get("ROBOT_TOKEN", "")
        if not token:
            raise SystemExit("ROBOT_TOKEN isn't set in server/.env (the brain needs the same one)")
        async with websockets.connect(self.url, max_size=2 ** 20) as ws:
            self.ws = ws
            await ws.send(json.dumps({"type": "hello", "who": "desk-robot", "fw": "virtual", "token": token,
                                      "boot": "virtual robot", "up_s": int(time.monotonic() - self.started),
                                      "link_drops": self.links}))
            self.links += 1
            log(f"connected to the brain at {self.url}")
            tasks = [asyncio.create_task(self._camera_loop(ws)), asyncio.create_task(self._heartbeat(ws))]
            try:
                async for message in ws:
                    if isinstance(message, bytes):
                        if message[:1] == b"\x01" and self.speaker is not None:
                            self.speaker.audio(message[1:])
                        continue
                    try:
                        event = json.loads(message)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        await self._handle(ws, event)
            finally:
                for t in tasks:
                    t.cancel()
                self.ws = None
                self.close_code = ws.close_code
                log({1008: "the brain refused the token: check ROBOT_TOKEN in server/.env. Stopping.",
                     1012: "another robot on this computer took over (is a second virtual robot running?). "
                           "Stopping, so the two don't keep knocking each other off.",
                     1013: "the brain already has a robot connected; trying again in 3 s",
                     }.get(ws.close_code, "the brain closed the connection; trying again in 3 s"))

    async def _handle(self, ws, event: dict) -> None:
        kind = event.get("type")
        if kind == "stream":
            self.streaming = bool(event.get("on"))
            self.fps = max(1.0, min(30.0, float(event.get("fps") or 10)))
            self.size = STREAM_SIZES.get(event.get("size"), self.size)
            log(f"camera {'on' if self.streaming else 'off'} ({self.size[0]}x{self.size[1]}, {self.fps:g} fps)")
        elif kind == "snapshot":
            size = SNAPSHOT_SIZES.get(event.get("size"), SNAPSHOT_SIZES["xga"])
            jpeg = await asyncio.to_thread(self.camera.jpeg, size, 90)
            if jpeg:
                await ws.send(b"\x03" + jpeg)
        elif kind == "mic":
            self.mic_on = bool(event.get("on"))
            self._start_mic() if self.mic_on else self._stop_mic()
        elif kind == "speak_begin":
            self.speaker.begin()
        elif kind == "speak_end":
            self.speaker.end()
            with self.speaker.lock:
                nothing_left = not self.speaker.buf
            if nothing_left:              # a reply with no audio, or one that already played out
                self._spoken()
        elif kind == "volume":
            try:
                self.speaker.volume = max(0.0, min(1.0, float(event.get("level"))))
            except (TypeError, ValueError):
                pass
        elif kind in ("pan", "tilt"):
            log(f"head: {kind} {event.get('deg')}°")
        elif kind == "emotion":
            log(f"face: {event.get('name')}")
        elif kind == "asleep":
            log("asleep" if event.get("on") else "awake")
        elif kind == "drawing":
            log("drawing on the face" if event.get("ms") else "drawing gone, face back")
        # mouth, glance, settings, face: nothing to show yet (stage 3)

    def _spoken(self) -> None:
        """A reply has played out: tell the brain, so it listens again."""
        if self.ws is not None and self.loop is not None:
            self.loop.create_task(self._send_json({"type": "speak_done", "dry_ms": 0}))

    async def _send_json(self, payload: dict) -> None:
        try:
            if self.ws is not None:
                await self.ws.send(json.dumps(payload))
        except websockets.ConnectionClosed:
            pass

    async def _camera_loop(self, ws) -> None:
        while True:
            began = time.monotonic()
            if self.streaming:
                jpeg = await asyncio.to_thread(self.camera.jpeg, self.size)
                if jpeg:
                    await ws.send(b"\x02" + jpeg)
            await asyncio.sleep(max(0.0, 1 / self.fps - (time.monotonic() - began)))

    async def _heartbeat(self, ws) -> None:
        while True:
            await ws.send(json.dumps({"type": "state", "pan": 0.0, "emotion": "neutral"}))
            await asyncio.sleep(5)

    def _start_mic(self) -> None:
        if self.mic is not None:
            return

        def heard(data, _frames, _time, _status) -> None:
            pcm = b"\x01" + bytes(data)
            self.loop.call_soon_threadsafe(self._send_audio, pcm)

        try:
            self.mic = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=MIC_FRAME, device=self.mic_device,
                                         callback=heard)
            self.mic.start()
            log(f"listening through \"{sd.query_devices(self.mic.device)['name']}\"")
        except Exception as e:
            self.mic = None
            log(f"can't open the microphone ({e}); on a Mac, let your terminal use it in Privacy & Security")

    def _send_audio(self, pcm: bytes) -> None:
        if self.ws is not None and self.mic_on:
            self.loop.create_task(self._send_bytes(pcm))

    async def _send_bytes(self, data: bytes) -> None:
        try:
            if self.ws is not None:
                await self.ws.send(data)
        except websockets.ConnectionClosed:
            pass

    def _stop_mic(self) -> None:
        if self.mic is not None:
            self.mic.stop()
            self.mic.close()
            self.mic = None


def list_devices() -> None:
    print("Webcams (--camera):")
    for i in range(6):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"  {i}: {int(w)}x{int(h)}")
        cap.release()
    print("\nAudio (the system default input and output are used):")
    print(sd.query_devices())


def main() -> None:
    p = argparse.ArgumentParser(description="A virtual robot: this computer's webcam, mic and speakers.")
    p.add_argument("--camera", type=int, default=0, help="which webcam (default 0)")
    p.add_argument("--url", default="ws://127.0.0.1:8765", help="the brain (default ws://127.0.0.1:8765)")
    p.add_argument("--mic", default=os.environ.get("MIC_DEVICE") or "",
                   help="microphone, by part of its name (default: MIC_DEVICE in server/.env, else the system's)")
    p.add_argument("--speaker", default="", help="speaker, by part of its name (default: the system's)")
    p.add_argument("--list", action="store_true", help="list webcams and audio devices, then quit")
    args = p.parse_args()
    if args.list:
        list_devices()
        return
    robot = VirtualRobot(args.url, Camera(args.camera), audio_device(args.mic, "input"),
                         audio_device(args.speaker, "output"))
    try:
        asyncio.run(robot.run())
    except KeyboardInterrupt:
        log("stopped")


if __name__ == "__main__":
    main()
