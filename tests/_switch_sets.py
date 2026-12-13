"""Switch sets for tests of the stage rules: which switches (faces, plates) a deployment allows or a library has on."""

from __future__ import annotations

from src.domain.stage_choice import SWITCHES, Switch


ALL: frozenset[Switch] = SWITCHES
NONE: frozenset[Switch] = frozenset()


def faces_switch(flag: bool) -> frozenset[Switch]:
    """The faces switch alone, or nothing."""
    return frozenset({'faces'}) if flag else NONE
