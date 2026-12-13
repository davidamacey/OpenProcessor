"""A photo whose text read failed says so, with the plain reason and the retry the backend offers."""

from __future__ import annotations

import pytest

from src.domain.text_read_words import FAILED_FALLBACK, failed_sentence
from src.schemas.curation.library_photo_detail import PhotoText
from src.services.library.photo_detail import photo_text


def test_a_done_read_is_available_with_no_failure() -> None:
    assert photo_text('done', None, 'TAP', 'photo') == PhotoText(ocr='TAP', available=True)


def test_a_pending_read_is_not_available_and_not_failed() -> None:
    assert photo_text(None, None, '', 'photo') == PhotoText(ocr='', available=False)
    assert photo_text('pending', 'staged', '', 'photo') == PhotoText(ocr='', available=False)


def test_a_failed_read_says_it_failed_with_the_reason_and_offers_the_ocr_retry() -> None:
    text = photo_text('failed', 'engine_error', '', 'photo')
    assert text.available is False
    assert text.failure == failed_sentence('engine_error')
    assert text.retry_scope == 'ocr'


def test_a_failed_read_of_a_video_has_no_retry() -> None:
    text = photo_text('failed', 'error', '', 'video')
    assert text.failure is not None
    assert text.retry_scope is None


@pytest.mark.parametrize('reason', [None, '', 'some engine detail text'])
def test_an_unknown_reason_gets_the_general_sentence(reason: str | None) -> None:
    assert failed_sentence(reason) == FAILED_FALLBACK
