"""Every wire model the library contract publishes has a name of its own.

Two models of one name (chapter 11's backup verify body and chapter 16's phone verify body were both
``VerifyRequest`` when the chapter lines joined) make pydantic publish both under their module paths
(``src__schemas__...``), so a client that reads a model by its name finds none. The contract generator
collects the models of ``LIBRARY_MODEL_MODULES``; their names must not repeat.
"""

from __future__ import annotations

import importlib
from collections import Counter

from scripts.codegen import export_api_contracts as export


def test_no_two_library_wire_models_share_a_name() -> None:
    names = Counter(
        model.__name__
        for module in export.LIBRARY_MODEL_MODULES
        for model in importlib.import_module(module).WIRE_MODELS
    )
    assert sorted(n for n, count in names.items() if count > 1) == []
