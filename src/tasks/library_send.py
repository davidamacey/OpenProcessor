"""Task of a send to a project: a thin registration over the library's send job (the combine's send
job with each page read again through the library's created clauses)."""

from __future__ import annotations

from src.services.library.send_to_project import run_library_send
from src.tasks.runtime.register import register_job


register_job('library_send', run_library_send)
