"""Browser-look references of the Email, Groups and Remote access screens (1440 and 430 px)."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from looks import LOOKS, compare
from test_account_sharing_screens import serve


@LOOKS
def test_email_groups_and_remote_access(stub, page, app_url, assert_snapshot, look):
    serve(stub)
    page.set_viewport_size(look)
    for name, path, ready in (
        ('email', '/account?tab=email', 'account-body'),
        ('groups', '/account?tab=groups', 'group-card'),
        ('remote-access', '/admin/remote-access', 'remote-check'),
    ):
        page.goto(f'{app_url}{path}')
        page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)
        page.wait_for_load_state('networkidle')
        compare(assert_snapshot, page, f'{name}-{look["width"]}.png')
