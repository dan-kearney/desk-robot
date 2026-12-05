"""Looking for something: "Rocky, look for the cat", "find my keys", "look for me".

The `look_for` ability. The model turns what you ask into one yes/no question about a camera picture, like
watch_for ("Is there a cat in the picture?"). He checks where the head points first, then turns the head through
SEARCH_PANS (the side it's turned to first) at SEARCH_TILT, and at each stop, once the head has arrived and settled
(SEARCH_SETTLE_S), asks that question of a sharp still taken there (the stream's small frames can't read a book's
title from across the room) (decisions.py: the Decisions API or the
language model). At SEARCH_YES_PROB or more he's found it: the head stays there and he says where it is, in his own
words (main.py hands the model a note). Nobody/nothing anywhere: the head goes back to the middle and he says so.

Looking for you yourself (`person`, or "look for me" said straight out) doesn't need the question: the face detector
(tracker.py) sees a face in a frame or two, so each stop waits SEARCH_DWELL_S watching for one, and face tracking,
switched on first, takes over the moment it does. Not found: tracking stays on, so he follows you when you're back.

Any move of his own or a new search ends one (main.py calls stop()).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import openai

from . import config

STEP_S = 0.1    # how often a stop checks for a face

TOOL = {
    "type": "function",
    "function": {
        "name": "look_for",
        "description": (
            "Look around the room for something with your head and camera: your human (\"look for me\", \"where am "
            "I?\"), the cat, their keys, a toy, anything they ask you to find or look for. You check where you're "
            "pointing, then turn your head from side to side looking until you find it. You'll be told whether you "
            "found it and see the picture, so before using it say only that you'll look, in one short line."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "thing": {"type": "string", "description": "What you're looking for, in a few words: \"the cat\"."},
                "question": {
                    "type": "string",
                    "description": (
                        "A short, plain yes/no question about ONE camera picture: yes when it's in view. Name what "
                        "shows from anywhere: \"Is there a cat in the picture?\", \"Is there a set of keys in the "
                        "picture?\". Not needed with person."
                    ),
                },
                "person": {"type": "boolean",
                           "description": "true when it's your human themselves you're looking for."},
            },
            "required": ["thing"],
        },
    },
}


class Search:
    def __init__(self, send: Callable[[dict], Awaitable[object]], tracker,
                 decide: Callable[[str, bytes], float | None] | None = None,
                 picture: Callable[[], Awaitable[bytes | None]] | None = None,
                 sleep: Callable[[float], Awaitable[object]] = asyncio.sleep) -> None:
        self.send = send              # send_to_robot
        self.tracker = tracker        # its face, its enabled switch, its copy of the head's pose and motion
        self.decide = decide          # decide(question, jpeg) -> probability of yes (blocking; runs in an executor)
        self.picture = picture        # a sharp picture taken from here, upright (a snapshot, else the stream frame)
        self.sleep = sleep
        self.react: Callable[[str, str], Awaitable[object]] | None = None   # (outcome, thing): "found" / "nothing"
        self.run = 0
        self.active = False
        self.thing = ""
        self.found_at: tuple[float, float] | None = None

    # ── what main.py calls ──────────────────────────────────────────────────────────────────────────────────────

    def start(self, thing: str, question: str | None = None) -> None:
        """Look for `thing`: by `question` about the picture, or None for your face (tracking must be on)."""
        self.run += 1
        self.active, self.thing, self.found_at = True, thing, None
        asyncio.ensure_future(self._go(self.run, question))

    def stop(self) -> None:
        if self.active:
            print(f"search: stopped looking for {self.thing}")
        self.run += 1
        self.active = False

    def sees_face(self) -> bool:
        return self.tracker.face is not None or self.tracker.tracking

    def order(self) -> list[float]:
        """Where to look, the side the head is already turned to first."""
        right = [p for p in config.SEARCH_PANS if p > 0]
        left = [p for p in config.SEARCH_PANS if p < 0]
        return right + left if self.tracker.pan > 0 else left + right

    # ── the looking ─────────────────────────────────────────────────────────────────────────────────────────────

    async def _go(self, run: int, question: str | None) -> str:
        try:
            outcome = await self._look_around(run, question)
        except Exception as e:      # a bug in here mustn't leave the head swinging
            print(f"search: stopped by an error: {e}")
            outcome = "stopped"
        if self.run == run:
            self.active = False
            if outcome in ("found", "nothing") and self.react is not None:
                await self.react(outcome, self.thing)
        return outcome

    async def _look_around(self, run: int, question: str | None) -> str:
        print(f"search: looking for {self.thing}" + (f" — {question}" if question else " (a face)"))
        here = await self._check(run, question, first=True)
        if here != "no":
            return here
        for pan in self.order():
            if not await self._go_to(run, pan, config.SEARCH_TILT):
                return "stopped"
            outcome = await self._check(run, question)
            if outcome != "no":
                return outcome
        print(f"search: no {self.thing} anywhere — head back to the middle")
        await self._go_to(run, 0.0, 0.0)
        return "nothing"

    def _on(self, run: int, question: str | None) -> bool:
        return self.run == run and (question is not None or self.tracker.enabled)

    async def _go_to(self, run: int, pan: float, tilt: float) -> bool:
        if self.run != run:
            return False
        await self.send({"type": "pan", "deg": pan})
        await self.send({"type": "tilt", "deg": tilt})
        self.tracker.note_pose(pan=pan, tilt=tilt)
        return True

    async def _check(self, run: int, question: str | None, first: bool = False) -> str:
        """Here: "found", "no" or "stopped". A face: watch until the head has arrived and SEARCH_DWELL_S more. A
        thing: once the head has arrived and settled, ask about one fresh picture."""
        if question is None:
            if first:
                return "there" if self.sees_face() else "no"     # in view already: tracking has it, nothing to say
            waited, wait = 0.0, self.tracker.arrival_in() + config.SEARCH_DWELL_S
            while waited < wait:
                if not self._on(run, question):
                    return "stopped"
                if self.sees_face():
                    return self._found()
                await self.sleep(STEP_S)
                waited += STEP_S
            return self._found() if self.sees_face() else "no"
        await self.sleep(0.0 if first else self.tracker.arrival_in() + config.SEARCH_SETTLE_S)
        if not self._on(run, question):
            return "stopped"
        jpeg = await self.picture() if self.picture is not None else None
        if not self._on(run, question):
            return "stopped"
        if jpeg is None:
            return "no"
        loop = asyncio.get_running_loop()
        try:
            p = await loop.run_in_executor(None, self.decide, question, jpeg)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            print(f"search: the key was refused ({e.status_code}) — stopping")
            return "stopped"
        except Exception as e:     # no internet, a slow answer: count it as not seen here
            print(f"search: a look failed ({str(e)[:120]})")
            return "no"
        if not self._on(run, question):
            return "stopped"
        print(f"search: {('refused' if p is None else f'{p:.2f}')} at pan {self.tracker.pan:.0f}")
        return self._found() if p is not None and p >= config.SEARCH_YES_PROB else "no"

    def _found(self) -> str:
        self.found_at = (self.tracker.pan, self.tracker.tilt)
        print(f"search: found {self.thing} at pan {self.tracker.pan:.0f}, tilt {self.tracker.tilt:.0f}")
        return "found"
