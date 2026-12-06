"""One byte formatter: the API's size words and the ingest script's preview print the same thing."""

import pytest

from src.utils.byte_format import format_bytes


@pytest.mark.parametrize(
    ('size', 'text'),
    [
        (0, '0.0 B'),
        (1023, '1023.0 B'),
        (1024, '1.0 KB'),
        (5 * 1024**2, '5.0 MB'),
        (3 * 1024**3, '3.0 GB'),
        (1024**4, '1.0 TB'),
        (1024**5, '1.0 PB'),
    ],
)
def test_format_bytes_steps_by_1024(size: int, text: str) -> None:
    assert format_bytes(size) == text
