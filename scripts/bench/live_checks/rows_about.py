"""Row ``about``: the About routes answer and the served build matches the installed image tag."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.bench.live_checks import verdict as v


if TYPE_CHECKING:
    from scripts.bench.live_checks.ctx import Ctx


def run(ctx: Ctx) -> v.Row:
    prefix = ctx.api.prefix
    about = ctx.api.get(f'{prefix}/about')
    lic = ctx.api.get(f'{prefix}/about/license')
    notices = ctx.api.get(f'{prefix}/about/notices')
    body = about.json() if about.status == 200 else None
    verdict, summary = v.about_verdict(body, lic.status, notices.status, ctx.args.image_tag)
    return v.Row(
        'about',
        verdict,
        'about, license and notices answer 200; release and build date served and matching the image tag',
        summary,
        {
            'image_tag': ctx.args.image_tag,
            'release_version': (body or {}).get('release_version'),
            'commit': (body or {}).get('commit'),
            'build_date': (body or {}).get('build_date'),
        },
    )
