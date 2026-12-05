"""What one scoring run of the chapter 9 kit holds, and how a row turns counts into a verdict (lane EK9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from scripts.bench._eval_api import PatchApi, judge
from scripts.library._import_common import ImportApi


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from scripts.bench._eval_api import Bar
    from scripts.bench._eval_sets_ch9 import WorkTree


class KitApi(ImportApi, PatchApi, Protocol):
    """The routes a kit row calls: JSON reads and writes, patches and the multipart upload."""


class UnregisteredBarError(LookupError):
    """A row asked for a bar that is not registered: nothing is scored without a bar written first."""


@dataclass(frozen=True)
class ImmichConfig:
    """Where the Immich import row finds its source: the server, the file holding its API key (read by path,
    never printed) and the folder the importer downloads originals into."""

    url: str
    key_file: Path
    landing: Path


@dataclass
class Run:
    """One library (one ``--project``) being scored against the sets in ``work``.

    ``root`` is the path the API itself reads the work folder from (the stack's mount of ``--work``), which is
    not always the path the script sees. ``folder_source`` names the folder source the folders row makes over the
    folders set (empty: the row's default name). ``judge_verdicts`` is the vision judge's answer for the colour row.
    ``edited_api`` is the library that holds the edited-copy stacks (``--edited-project``); ``None``: this one.
    ``immich`` is the source of the Immich import kind (``--immich-url``, ``--immich-key-file``,
    ``--immich-landing``); ``None`` for any other kind.
    """

    api: KitApi
    project: str
    work: WorkTree
    root: str
    timeout: float
    folder_source: str = ''
    judge_verdicts: dict[str, dict[str, bool]] | None = None
    import_kind: str = 'takeout'
    edited_api: KitApi | None = None
    edited_project: str = ''
    immich: ImmichConfig | None = None


def score(bars: Mapping[str, Bar], name: str, k: int, n: int, **extra: Any) -> dict[str, Any]:
    """The verdict of ``k`` of ``n`` against the registered bar ``name``; an unknown name raises."""
    bar = bars.get(name)
    if bar is None:
        raise UnregisteredBarError(f'no bar is registered under {name!r}')
    return {**judge(bar, k, n, 1), **extra}


def not_measured(bars: Mapping[str, Bar], name: str, reason: str) -> dict[str, Any]:
    """A bar that could not be scored yet, with the one thing it waits for (exit code 8 of the run)."""
    if name not in bars:
        raise UnregisteredBarError(f'no bar is registered under {name!r}')
    return {'bar': name, 'verdict': 'not_measured', 'reason': reason}
