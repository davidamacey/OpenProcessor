"""Project registry: the Postgres-backed in-process snapshot of every project,
and startup bootstrap of the ``default`` project row.

The package imports nothing itself: the modules are imported by name
(``src.services.projects.registry``, ``.bootstrap``, ...). An eager import here would make every
importer of a leaf such as ``membership`` also load ``bootstrap`` and ``lifecycle``, which open the
``op_vector`` role, and so make every queue's workers hold that role's password.

See the project-isolation design §2/§4.
"""
