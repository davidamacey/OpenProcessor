"""Routers of chapter 15 (sharing); route lanes append their routes to these objects.

``owner`` is the library's own side under ``/curation/projects/{project}/library`` (mounted with the
scoped routers); ``recipient`` is ``/curation/shared``, ``link`` is ``/curation/s`` and ``account`` holds
the signed-in person's ``/curation/account`` settings, the unsubscribe routes and the remote-access
check. :func:`src.routers.curation._mounting.mount_sharing` mounts the last three.
"""
