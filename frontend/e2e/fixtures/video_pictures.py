"""Where the marker of a video on the map is while the video is at its start, middle and end, and
the pictures of it, for the stubbed test and the live one.

The page's `[data-testid=video-marker]` carries `data-t`, the video time of the route point it
stands on. Seeking the player to a fraction of its length must bring the marker within
`MARKER_TOLERANCE_S` of the player's time (the gate's "within 1 s", row 18). When a pictures folder is
given (`--screenshots-dir`) each stage is also shot there, named by the video's id, never its file
name: a private clip's picture lands in a folder nobody opens, under a name that says nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pathlib import Path


MARKER = '[data-testid="video-marker"]'
MARKER_TOLERANCE_S = 1.0
SEEK_WAIT_MS = 15_000
STAGES = (('start', 0.0), ('middle', 0.5), ('end', 1.0))

# The player is a `<video>` or, for a transcoded version, the `<hlsjs-video>` element.
PLAYER_JS = "(document.querySelector('video') || document.querySelector('hlsjs-video'))"

# True once the page has a player that knows its length: a version the browser can play is ready
# (a `NaN` or 0 duration is a player still waiting for its source).
PLAYABLE_JS = f'() => {{ const v = {PLAYER_JS}; return !!v && v.duration > 0; }}'


def take(page: Any, directory: Path | None, image_id: str, stage: str) -> Path | None:
    """A full-page picture named `<image_id>-<stage>.png` in `directory`; nothing without one."""
    if directory is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{image_id}-{stage}.png'
    page.screenshot(path=str(path), full_page=True)
    return path


def seek_and_measure(page: Any, fraction: float) -> float:
    """Seek the player to `fraction` of its length, wait for the marker to follow it within the
    tolerance and return how far apart they ended up (seconds)."""
    page.evaluate(
        f'(f) => {{ const v = {PLAYER_JS}; v.pause(); v.currentTime = v.duration * f; }}', fraction
    )
    page.wait_for_function(
        f"""([sel, tol]) => {{
          const v = {PLAYER_JS};
          const m = document.querySelector(sel);
          return !!m && Math.abs(parseFloat(m.dataset.t) - v.currentTime) <= tol;
        }}""",
        arg=[MARKER, MARKER_TOLERANCE_S],
        timeout=SEEK_WAIT_MS,
    )
    return seek_offset(page)


def seek_offset(page: Any) -> float:
    """How far the marker is from the player's time now (seconds)."""
    return float(
        page.evaluate(
            f'([sel]) => Math.abs(parseFloat(document.querySelector(sel).dataset.t) - {PLAYER_JS}.currentTime)',
            [MARKER],
        )
    )


def check_marker_follows_video(
    page: Any, directory: Path | None, image_id: str
) -> dict[str, float]:
    """Seek to the start, the middle and the end; shoot each; the offset of marker and player at each
    stage. Raises Playwright's timeout error naming nothing private when the marker does not follow."""
    offsets: dict[str, float] = {}
    for stage, fraction in STAGES:
        offsets[stage] = seek_and_measure(page, fraction)
        take(page, directory, image_id, stage)
    return offsets
