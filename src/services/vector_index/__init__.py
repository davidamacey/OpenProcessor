"""The index interface over a space's vector table (plan 15 section 7): add or replace, delete,
search with a filter, rebuild.

* add or replace and delete: ``src.db.repos.vectors`` (``replace_vectors``, ``delete_vectors``);
* search with a filter: :mod:`src.services.vector_index.search`, on the path :mod:`.paths` picks;
* rebuild: :func:`src.services.vector_index.build.build_index` (``CREATE INDEX CONCURRENTLY``, then
  ``indisvalid`` checked before a space is ``ready``).
"""
