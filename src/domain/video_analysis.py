"""The numbers of video analysis (chapter 14, ``INTERFACE.md`` D3, D5 and section 6).

Sampling and segments are research run RV2's result; until its change note replaces them these
are the plan's defaults. The engine reads the same values through the request it is sent, so a
value here is the one place it is written in Python.
"""

from __future__ import annotations

from typing import Final


#: A frame is sampled every this many seconds (D3), plus the first frame after each scene change.
SAMPLE_EVERY_S: Final = 1.0
#: At most this many sampled frames per video (D3).
MAX_FRAMES_PER_VIDEO: Final = 3600

#: One storyboard tile every this many seconds, at most ``STORYBOARD_MAX_TILES`` tiles (D5).
STORYBOARD_EVERY_S: Final = 2.0
STORYBOARD_MAX_TILES: Final = 200
STORYBOARD_TILE_WIDTH_PX: Final = 160
#: Tiles are packed 10 x 10 into one JPEG sheet (D5).
STORYBOARD_SHEET_COLUMNS: Final = 10
STORYBOARD_SHEET_ROWS: Final = 10
STORYBOARD_SHEET_TILES: Final = STORYBOARD_SHEET_COLUMNS * STORYBOARD_SHEET_ROWS

#: A window: at most this much media time and this many sampled frames per engine call (section 6).
WINDOW_MAX_S: Final = 60.0
WINDOW_MAX_FRAMES: Final = 64

#: Refusals of section 6: a video longer than this, a frame larger than this on a side, or a window
#: whose decode errors exceed this share of its frames.
MAX_DURATION_S: Final = 6 * 3600
MAX_FRAME_SIDE_PX: Final = 8192
CORRUPT_WINDOW_SHARE: Final = 0.01

#: Face crops of a video face (section 6): at most this many per sampled frame, this wide.
FACE_CROPS_PER_FRAME: Final = 8
FACE_CROP_WIDTH_PX: Final = 160

#: The version of the analysis method: the analyser the ``video_analysis`` ledger rows name. The analysis lane
#: raises it when what it writes for a video changes, and every stored video is then analysed again.
ANALYSIS_VERSION: Final = '1'
