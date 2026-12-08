"""The one-click unsubscribe row fails, never crashes, on a mail without a literal address.

Gate op-gate34 (6 Dec): the invite carried ``List-Unsubscribe`` as RFC 2047 encoded words, and the row read
``[0]`` of an empty match (IndexError). RFC 2369 and RFC 8058 need the literal ``<https://...>``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from scripts.bench import _share_rows_roles as roles


if TYPE_CHECKING:
    from scripts.bench._share_run import Run


def test_a_mail_without_a_literal_unsubscribe_address_fails_the_row_it_does_not_crash_it() -> None:
    encoded = {'headers': {'List-Unsubscribe': ['=?utf-8?q?=3Chttps=3A//op.example/u=3E?=']}}
    (check,) = roles.unsubscribe_check(
        cast('Run', SimpleNamespace()), 'sam@example.test', [encoded]
    )
    assert check.name == 'one_click_unsubscribe'
    assert check.ok is False
