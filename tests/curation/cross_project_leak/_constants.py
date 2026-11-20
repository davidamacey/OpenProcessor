"""Project slugs, the route prefix and per-project names the isolation tests share."""

from __future__ import annotations

import uuid


API = '/curation'
SCOPED = f'{API}/projects/{{project}}'
SLUGS = ('default', 'alpha', 'beta')
CLASS_NAMES = {'default': 'default_cardinal', 'alpha': 'alpha_zebra', 'beta': 'beta_heron'}
#: The width of the primary item space's vector table (``vec.*`` is ``halfvec(1024)``): the seeded
#: vectors and the fake encoder match it, or ingest's vector insert is refused.
EMBED_DIM = 1024


def image_id(slug: str, n: int = 1) -> str:
    """The wire id of seeded image ``n`` of project ``slug``: 32 lowercase hex, as the derived-file
    routes require."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-img-{n:04d}').hex


def crop_wire_id(slug: str, n: int = 1) -> str:
    """The wire id of seeded item ``n`` of project ``slug`` in the record: 32 lowercase hex. The
    search documents of the same item keep the id ``<slug>-item-<n>`` (routes still on that path)."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-item-{n:04d}').hex


#: The items (and their numbers) each project holds as rows of the record.
RECORD_ITEMS = (1, 2, 3, 4)
#: The images each project holds as rows of the record (image 1 carries the items).
RECORD_IMAGES = (1, 2)


#: A well-formed image id no project holds.
UNKNOWN_IMAGE_ID = 'f' * 32


def cluster_uid(slug: str, n: int = 1) -> str:
    """The identity of seeded cluster ``n`` of project ``slug``."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-cluster-{n}'))
