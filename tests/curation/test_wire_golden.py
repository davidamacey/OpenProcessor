"""`serialize_item` output over 1,000 varied documents is pinned byte for byte."""

from __future__ import annotations

import hashlib
import json

from curation.wire_golden_docs import golden_docs
from src.services.curation.wire import serialize_item


# Re-pinned when ``thumbnail_url`` became a digest of the item's box (chapter 2, GEOREV): with the
# old ``?v=<geometry_revision>`` put back, the output hashes to
# f50d0138c89552b38e8a7b09c12b0d5803583b035e5ba5b3671a9e5889225898, so that field is the only change.
GOLDEN_SHA256 = '00605213e7d2fb7cc269ddbaf7d61079e6d0da73f6b4c356a6810c601a31514f'


def test_serialize_item_output_is_unchanged_over_1000_documents() -> None:
    state_fields = {'a': 'embedding_state_a', 'b': 'embedding_state_b'}
    blob = json.dumps(
        [
            serialize_item(doc, fid, state_fields=state_fields, api_prefix='/p')
            for fid, doc in golden_docs()
        ],
        sort_keys=False,
        default=str,
    ).encode()
    assert hashlib.sha256(blob).hexdigest() == GOLDEN_SHA256
