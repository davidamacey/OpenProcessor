"""What the moment search reads (chapter 14, lane L-VSR): two word indexes and the definer key readers for them.

``tsvector @@ tsquery`` is not ``LEAKPROOF``, so under the forced row-level security of the application role the
planner will not use a GIN index for it (PostgreSQL 18, "Row Security Policies":
https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``schema_0024/definer_reads.py`` explains the rule and the
shape of the functions, which are made from its template). Each function reads its index for the bound project and
returns keys only; the caller joins them by primary key, which is leakproof.

* ``ix_video_caption_text_words`` (V9): the cues of caption tracks, ``gin (project_id, text_fold)`` (the uuid
  operator class is from ``btree_gin``);
* ``ix_text_lines_video_words`` (V26): the words read in the picture of a sampled frame, an expression index over
  the same ``public.op_simple`` document the photo search copy is made with, for the lines that belong to a frame.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0024.definer_reads import FUNCTION_HEAD


INDEXES: Final = (
    # V9: words said or shown in captions, project_id = :p AND text_fold @@ :query
    (
        'CREATE INDEX ix_video_caption_text_words ON video_caption_text '
        'USING gin (project_id, text_fold)'
    ),
    # V26: words read in a video frame, read by ``op_video_frames_matching``
    (
        'CREATE INDEX ix_text_lines_video_words ON text_lines '
        "USING gin (project_id, to_tsvector('public.op_simple', text)) "
        'WHERE video_frame_key IS NOT NULL'
    ),
)

# Each function is given as its name, arguments, return type and body.
_FUNCTIONS: Final = (
    (
        'op_video_cues_matching',
        'q_query tsquery, q_max integer',
        'TABLE (caption_key bigint, seq integer)',
        (
            'SELECT c.caption_key, c.seq FROM public.video_caption_text AS c '
            'WHERE c.project_id = v_project AND c.text_fold @@ q_query LIMIT q_max'
        ),
    ),
    (
        'op_video_frames_matching',
        'q_query tsquery, q_max integer',
        'SETOF bigint',
        (
            'SELECT DISTINCT l.video_frame_key FROM public.text_lines AS l '
            'WHERE l.project_id = v_project AND l.video_frame_key IS NOT NULL '
            "AND to_tsvector('public.op_simple', l.text) @@ q_query LIMIT q_max"
        ),
    ),
)

SIGNATURES: Final = tuple(
    f'{name}({args.replace("q_query ", "").replace("q_max ", "")})'
    for name, args, _, _ in _FUNCTIONS
)
"""``name(argument types)`` of every function, as ``REVOKE`` and ``DROP`` name them."""

CREATE_STATEMENTS: Final = tuple(
    FUNCTION_HEAD.format(name=name, args=args, returns=returns, body=body)
    for name, args, returns, body in _FUNCTIONS
)

REVOKE_STATEMENT: Final = (
    f'REVOKE ALL ON FUNCTION {", ".join(f"public.{s}" for s in SIGNATURES)} FROM PUBLIC'
)

DROP_STATEMENT: Final = f'DROP FUNCTION {", ".join(f"public.{s}" for s in SIGNATURES)}'
