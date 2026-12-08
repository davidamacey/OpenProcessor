"""The label a person sees for a session's browser, made at read time from the stored user agent.

``ua-parser`` 1.0.2 (https://pypi.org/project/ua-parser/) reads the agent; the label uses the browser
and system families only, never the raw string (a person cannot read it, and it can carry a version
that identifies a device). An agent it cannot read, or an empty one, is "Unknown browser". The parse is
cached by string: a page of 200 sessions holds few distinct agents.
"""

from __future__ import annotations

from functools import lru_cache

from ua_parser import parse

from src.domain.account_words import DEVICE_FORMAT, DEVICE_UNKNOWN


@lru_cache(maxsize=512)
def device_label(user_agent: str) -> str:
    """ "Firefox on Linux", "Mobile Safari on iOS", the browser alone, or "Unknown browser"."""
    result = parse(user_agent)
    browser = result.user_agent.family if result.user_agent else None
    if browser is None:
        return DEVICE_UNKNOWN
    system = result.os.family if result.os else None
    return browser if system is None else DEVICE_FORMAT.format(browser=browser, system=system)
