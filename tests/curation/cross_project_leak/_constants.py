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
    search documents of the same item keep the id ``<slug>-item-<n>`` (routes still on that path), except
    those of :data:`WIRE_ID_DOCS`."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-item-{n:04d}').hex


#: The items (and their numbers) each project holds as rows of the record.
RECORD_ITEMS = (1, 2, 3, 4)
#: Items the sweep's writes act on, kept apart from ``RECORD_ITEMS`` so no write changes an item the
#: reads and the foreign-id check serve (a write folds the item again from its claims). All sit on
#: the second image. ``OPINION_ITEM`` has the VLM's class and a probe that disagrees with it (what
#: the dismissals act on); ``AUDIT_ITEM`` has a machine class and the detector's answer (the audit
#: draw takes it); ``GEOMETRY_ITEM`` is touched by the geometry routes only; ``PROPOSAL_ITEM`` is
#: what the VLM proposed a class that does not exist yet for.
OPINION_ITEM, AUDIT_ITEM, GEOMETRY_ITEM, PROPOSAL_ITEM = 5, 6, 7, 11
WRITE_ITEMS = (OPINION_ITEM, AUDIT_ITEM, GEOMETRY_ITEM, PROPOSAL_ITEM)
#: The unlabelled items that make up the residual pool the UMAP refit reads; with the write items
#: they clear the clustering floor (32 items) so the rebuild runs instead of answering 422.
POOL_ITEMS = tuple(range(12, 48))
#: The search documents of these items carry the record's wire id: the routes that choose their
#: items from the search index (the audit draw, the new-class resolve) write them in the record.
WIRE_ID_DOCS = (AUDIT_ITEM, PROPOSAL_ITEM)
#: The images each project holds as rows of the record (image 1 carries the items).
RECORD_IMAGES = (1, 2)


#: A well-formed image id no project holds.
UNKNOWN_IMAGE_ID = 'f' * 32


def cluster_uid(slug: str, n: int = 1) -> str:
    """The identity of seeded cluster ``n`` of project ``slug``."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-cluster-{n}'))
