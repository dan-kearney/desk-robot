"""A virtual robot: your computer's webcam, microphone and speakers standing in for the real one.

    cd server
    .venv/bin/python virtual_robot.py            # with the brain running (launcher.py, or python -m brain.main)

It connects to the brain the way the robot does (docs/protocol.md): the same hello with ROBOT_TOKEN from
server/.env, camera JPEGs while the brain asks for them, a sharp still for each `snapshot`, the microphone while
`mic` is on, and Rocky's voice played on this computer, answered with `speak_done` once it has played out. The
brain can't tell it from the real robot, so it runs exactly the code it runs for the robot.

The head (stage 2): a webcam can't turn, so the picture is a window cut out of the webcam's wider view, and turning
the head slides the window, at the speed the real neck moves (the brain's own copy of the firmware's motion). One
degree of head turn moves the picture as far as it would on the real robot (TRACK_HFOV / TRACK_VFOV in
brain/config.py), so `look` sees somewhere new and face tracking settles on your face like the real one. The webcam
only sees so far: past its edge the head still turns, and the picture stops at the edge. --window sets how much of
the webcam's height the window is (0.5-1, default 0.75): smaller turns further, larger shows more at once.

No face yet: emotions and drawings are printed, not shown.

Talking over him (echo cancelling): the mic stays open while Rocky speaks, so you can cut in. His own voice, coming
out of the speaker and back into the mic, is taken out first by WebRTC's echo canceller (the one browsers use for
calls; the `livekit` package), fed with exactly what the speaker played. The hello says `"aec": true`, and the
brain then listens while he talks and stops him (`speak_stop`) when you do. Without livekit installed, or with
--no-aec, it works as before: the brain mutes the mic while he speaks.

The camera picture: the real camera sits on its side in the head, and the brain turns every frame upright
(camera rotation in the dashboard's Settings, CAMERA_MIRROR in brain/config.py). This sends the webcam picture
turned the opposite way, so after the brain's turn it comes out upright, in the robot's own portrait shape. Leave
the dashboard's camera rotation as it is.

Options: --camera N (which webcam, default 0), --window F (see above), --mic NAME and --speaker NAME (part of a device's name; the mic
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
from brain.tracker import Motion      # the brain's copy of how the firmware moves the neck

AEC_FRAME = 160                # the echo canceller works on 10 ms frames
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


# ── The neck ────────────────────────────────────────────────────────────────────────────────────────────────────────

class Neck:
    """Where the head points, moving to each command at the real neck's speed and acceleration. Read from the camera
    threads and set from the connection, so it has a lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.axes = {"pan": Motion(config.TRACK_PAN_SPEED, config.TRACK_PAN_ACCEL),
                     "tilt": Motion(config.TRACK_TILT_SPEED, config.TRACK_TILT_ACCEL)}
        self.limits = {"pan": (-config.TRACK_PAN_LIMIT, config.TRACK_PAN_LIMIT),
                       "tilt": (config.TRACK_TILT_MIN, config.TRACK_TILT_MAX)}

    def move(self, axis: str, deg: float) -> None:
        lo, hi = self.limits[axis]
        with self.lock:
            self.axes[axis].set_target(max(lo, min(hi, float(deg))), time.time())

    def speed(self, axis: str, speed: float, accel: float) -> None:
        """The `motion` message: dances run the neck faster, then put the everyday limits back."""
        with self.lock:
            m = self.axes[axis]
            m.advance(time.time())
            if speed > 0:
                m.speed = speed
            if accel > 0:
                m.accel = accel

    def pose(self) -> tuple[float, float]:
        now = time.time()
        with self.lock:
            for m in self.axes.values():
                m.advance(now)
            return self.axes["pan"].pos, self.axes["tilt"].pos


# ── The camera ──────────────────────────────────────────────────────────────────────────────────────────────────────

class Camera:
    """The webcam, read on its own thread so a slow camera never holds up the connection. Pictures come out shaped
    and turned like the real robot's sensor, so the brain's own turn makes them upright."""

    def __init__(self, index: int, neck: Neck | None = None, window: float = 0.75) -> None:
        self.neck = neck
        self.window = max(0.3, min(1.0, window))
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"can't open webcam {index} (on a Mac: System Settings > Privacy & Security > Camera, "
                             "let your terminal use it; --list shows the webcams)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # as wide as it goes: the window slides across it
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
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
        img = self._look(img, out_w / out_h)
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        # Undo what the brain will do (turn clockwise, then mirror): mirror first, then turn the other way.
        if self.mirror:
            img = cv2.flip(img, 1)
        back = (360 - self.rotate) % 360
        if back:
            img = cv2.rotate(img, _TURN[back])
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None


    def fovs(self) -> tuple[float, float]:
        """The real camera's field of view across and up the upright picture, in head degrees (a quarter turn swaps
        the sensor's wide and narrow sides, as in tracker.py)."""
        if self.rotate % 180:
            return config.TRACK_VFOV, config.TRACK_HFOV
        return config.TRACK_HFOV, config.TRACK_VFOV

    def window_size(self, frame_w: int, frame_h: int, aspect: float) -> tuple[float, float]:
        """The window's width and height in webcam pixels: `window` of the webcam's height, at the robot's aspect."""
        ch = frame_h * self.window
        cw = ch * aspect
        if cw > frame_w * self.window:      # a tall window on a narrow webcam: fit the width instead
            cw = frame_w * self.window
            ch = cw / aspect
        return cw, ch

    def reach(self, frame_w: int, frame_h: int, aspect: float) -> tuple[float, float]:
        """How far the head can turn (pan, tilt, either way, in degrees) before the window meets the webcam's edge."""
        cw, ch = self.window_size(frame_w, frame_h, aspect)
        fov_x, fov_y = self.fovs()
        return (frame_w - cw) / 2 / (cw / fov_x), (frame_h - ch) / 2 / (ch / fov_y)

    def _look(self, img: np.ndarray, aspect: float) -> np.ndarray:
        """The window of the webcam picture the head points at. Turning right (pan +) moves the window right, so the
        room moves left in the picture; looking up (tilt +) moves it up, so the room moves down: config.py's check
        for a real head."""
        h, w = img.shape[:2]
        cw, ch = self.window_size(w, h, aspect)
        fov_x, fov_y = self.fovs()
        pan, tilt = self.neck.pose() if self.neck is not None else (0.0, 0.0)
        cx = w / 2 + pan * cw / fov_x
        cy = h / 2 - tilt * ch / fov_y
        cx = max(cw / 2, min(w - cw / 2, cx))     # past the webcam's edge: the picture stops there
        cy = max(ch / 2, min(h - ch / 2, cy))
        x0, y0 = int(round(cx - cw / 2)), int(round(cy - ch / 2))
        return img[y0:y0 + int(round(ch)), x0:x0 + int(round(cw))]

    def describe(self) -> str:
        """The webcam's size and how far the head can look in it, for the start-up line."""
        for _ in range(40):
            with self.lock:
                img = self.latest
            if img is not None:
                break
            time.sleep(0.05)
        else:
            return "no picture from the webcam yet"
        self._refresh_turn()
        h, w = img.shape[:2]
        aspect = 3 / 4 if self.rotate in (90, 270) else 4 / 3
        rp, rt = self.reach(w, h, aspect)
        return f"webcam {w}x{h}; the head can look about {rp:.0f}° left/right and {rt:.0f}° up/down in it"


# ── The speaker ─────────────────────────────────────────────────────────────────────────────────────────────────────

class Speaker:
    """Plays Rocky's voice as it arrives, and says when a reply has played out (the brain keeps the mic muted until
    then, so he doesn't hear himself)."""

    def __init__(self, on_done, device: int | None = None) -> None:
        self.on_done = on_done            # called from the audio thread when a reply has played out
        self.echo: EchoCanceller | None = None   # told everything that's played, when there is one
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.ended = True                 # speak_end seen for the current reply
        self.dropping = False             # cut off: audio still on its way is thrown away until the next reply
        self.volume = 0.7
        self.stream = sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16", callback=self._play,
                                         device=device)
        self.stream.start()

    def begin(self) -> None:
        with self.lock:
            self.buf.clear()
            self.ended = False
            self.dropping = False

    def audio(self, pcm: bytes) -> None:
        with self.lock:
            if not self.dropping:
                self.buf += pcm

    def end(self) -> None:
        with self.lock:
            self.ended = True

    def stop(self) -> None:
        """Cut off: drop what hasn't played yet."""
        with self.lock:
            self.buf.clear()
            self.ended = True
            self.dropping = True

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
        if self.echo is not None:
            self.echo.played(bytes(out))
        if done:
            self.on_done()


class EchoCanceller:
    """Takes Rocky's voice out of what the mic hears. The speaker hands over everything it plays (silence too, so
    the two stay lined up); the mic, before each frame of its own, feeds those to the canceller as the far end. Only
    the mic's thread calls into WebRTC. `delay_ms` is the speaker's latency plus the mic's: how long after a sample
    is played the mic hears it. WebRTC finds the exact delay itself, so this is a starting point."""

    BYTES = AEC_FRAME * 2

    def __init__(self, delay_ms: int, apm=None, frame=None) -> None:
        if apm is None:
            from livekit import rtc       # optional: pip install livekit
            apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=True, high_pass_filter=True)
            frame = rtc.AudioFrame
        self.apm, self._frame = apm, frame
        self.delay_ms = max(0, int(delay_ms))
        self.lock = threading.Lock()
        self.far: list[bytes] = []
        self._far_part = b""
        self._near_part = b""

    def played(self, pcm: bytes) -> None:
        """What the speaker just played (its thread)."""
        with self.lock:
            data = self._far_part + pcm
            whole = len(data) - len(data) % self.BYTES
            self.far.extend(data[i:i + self.BYTES] for i in range(0, whole, self.BYTES))
            self._far_part = data[whole:]
            if len(self.far) > 300:       # 3 s: the mic isn't running; keep only the latest
                del self.far[:-300]

    def heard(self, pcm: bytes) -> bytes:
        """The mic's frame with Rocky taken out (the mic's thread). The robot's 30 ms frames come back the same
        length; any other size comes back in whole 10 ms frames, the rest held for the next."""
        with self.lock:
            far, self.far = self.far, []
        for f in far:
            self.apm.process_reverse_stream(self._frame(bytearray(f), RATE, 1, AEC_FRAME))
        data = self._near_part + pcm
        whole = len(data) - len(data) % self.BYTES
        out = bytearray()
        for i in range(0, whole, self.BYTES):
            frame = self._frame(bytearray(data[i:i + self.BYTES]), RATE, 1, AEC_FRAME)
            self.apm.set_stream_delay_ms(self.delay_ms)
            self.apm.process_stream(frame)
            out += bytes(frame._data)
        self._near_part = data[whole:]
        return bytes(out)


def echo_canceller(delay_ms: int) -> EchoCanceller | None:
    try:
        return EchoCanceller(delay_ms)
    except ImportError:
        log("no echo cancelling (pip install livekit): the brain will mute the mic while Rocky talks")
    except Exception as e:
        log(f"no echo cancelling ({e}): the brain will mute the mic while Rocky talks")
    return None


# ── The robot ───────────────────────────────────────────────────────────────────────────────────────────────────────

class VirtualRobot:
    def __init__(self, url: str, camera: Camera, mic: int | None = None, speaker: int | None = None,
                 aec: bool = True) -> None:
        self.url = url
        self.aec = aec
        self.echo: EchoCanceller | None = None
        self.neck = camera.neck or Neck()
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
        if self.aec:
            delay = self.speaker.stream.latency * 1000 + 40     # its output, plus the mic's (~40 ms on a Mac)
            self.echo = self.speaker.echo = echo_canceller(round(delay))
            if self.echo is not None:
                log(f"echo cancelling on (starting delay {self.echo.delay_ms} ms): you can talk over him")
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
                                      "link_drops": self.links, "aec": self.echo is not None}))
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
        elif kind == "speak_stop":
            self.speaker.stop()
            self._spoken()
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
            try:
                self.neck.move(kind, float(event.get("deg")))
            except (TypeError, ValueError):
                pass
        elif kind == "motion":
            try:
                self.neck.speed(event.get("axis") if event.get("axis") in ("pan", "tilt") else "pan",
                                float(event.get("speed") or 0), float(event.get("accel") or 0))
            except (TypeError, ValueError):
                pass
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
            await ws.send(json.dumps({"type": "state", "pan": round(self.neck.pose()[0], 1), "emotion": "neutral"}))
            await asyncio.sleep(5)

    def _start_mic(self) -> None:
        if self.mic is not None:
            return

        def heard(data, _frames, _time, _status) -> None:
            pcm = bytes(data)
            if self.echo is not None:
                pcm = self.echo.heard(pcm)
            pcm = b"\x01" + pcm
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
    p.add_argument("--window", type=float, default=0.75,
                   help="how much of the webcam's height the head's view is, 0.5-1 (default 0.75)")
    p.add_argument("--mic", default=os.environ.get("MIC_DEVICE") or "",
                   help="microphone, by part of its name (default: MIC_DEVICE in server/.env, else the system's)")
    p.add_argument("--speaker", default="", help="speaker, by part of its name (default: the system's)")
    p.add_argument("--no-aec", action="store_true", help="no echo cancelling: the brain mutes the mic while he talks")
    p.add_argument("--list", action="store_true", help="list webcams and audio devices, then quit")
    args = p.parse_args()
    if args.list:
        list_devices()
        return
    camera = Camera(args.camera, Neck(), args.window)
    log(camera.describe())
    robot = VirtualRobot(args.url, camera, audio_device(args.mic, "input"), audio_device(args.speaker, "output"),
                         aec=not args.no_aec)
    try:
        asyncio.run(robot.run())
    except KeyboardInterrupt:
        log("stopped")


if __name__ == "__main__":
    main()
