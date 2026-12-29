"""Visual tests borrow the stubs of the behaviour tests beside them, so the folders of those stubs go on the path.
Their browser draws in software, so a picture is the same on a machine with and without a graphics card."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Browser, BrowserType


STUBBED = Path(__file__).resolve().parents[1]
for folder in (STUBBED, STUBBED / 'library'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(scope='session')
def browser(
    browser_type: BrowserType, browser_type_launch_args: dict[str, Any]
) -> Iterator[Browser]:
    """A browser of its own on SwiftShader, the renderer inside the pinned Chromium.

    The edges of icons are drawn differently by each graphics card and driver. The other tests keep the
    card: the map needs WebGL2.
    """
    options = {**browser_type_launch_args, 'args': ['--use-gl=angle', '--use-angle=swiftshader']}
    browser = browser_type.launch(**options)
    yield browser
    browser.close()
