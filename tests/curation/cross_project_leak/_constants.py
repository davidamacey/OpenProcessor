"""Project slugs, the route prefix and per-project names the isolation tests share."""

from __future__ import annotations

import uuid


API = '/curation'
SCOPED = f'{API}/projects/{{project}}'
SLUGS = ('default', 'alpha', 'beta')
CLASS_NAMES = {'default': 'default_cardinal', 'alpha': 'alpha_zebra', 'beta': 'beta_heron'}
EMBED_DIM = 8


def image_id(slug: str, n: int = 1) -> str:
    """The wire id of seeded image ``n`` of project ``slug``: 32 lowercase hex, as the derived-file
    routes require."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-img-{n:04d}').hex


#: A well-formed image id no project holds.
UNKNOWN_IMAGE_ID = 'f' * 32


def cluster_uid(slug: str, n: int = 1) -> str:
    """The identity of seeded cluster ``n`` of project ``slug``."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-cluster-{n}'))
