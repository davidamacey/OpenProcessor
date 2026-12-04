"""The one fold of a name in SQL: how the parser folds a word, taken from a column.

Accents off (``unaccent``), lower case, every run of characters that is no letter or digit one space. SQL is the
only fold: the understanding's vocabulary reads and the loader that stores the alias keys both build their key
with :func:`folded_sql`, so a typed name and a stored one meet by the same rule (PostgreSQL 18, "unaccent":
https://www.postgresql.org/docs/18/unaccent.html).
"""

from __future__ import annotations


def folded_sql(column: str) -> str:
    """``column`` as the parser folds a word (accents off, lower case, one space between words)."""
    return f"btrim(regexp_replace(lower(public.unaccent({column})), '[^[:alnum:]]+', ' ', 'g'))"
