"""The wire models of a share answer (chapter 15 INTERFACE sections 10 and 11, lane L-SV; offline).

What a share can never serve (a text line, a face box, a favourite, a pick, a media kind, a server path) has
no field in any answer, and what a frontend must not decide itself (a role's name, a sentence about the
activity, "comments are off", the longest comment, the alt text) is a served field.
"""

from __future__ import annotations

from typing import Any

from src.domain.share_words import COMMENTS_OFF_WORDS, activity_sentence, role_label
from src.schemas.curation import sharing_reads


def _walk(schema: Any, found: set[str]) -> set[str]:
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == 'properties' and isinstance(value, dict):
                found.update(value)
            _walk(value, found)
    elif isinstance(schema, list):
        for item in schema:
            _walk(item, found)
    return found


def test_no_share_answer_has_a_field_for_text_a_face_a_favourite_a_pick_or_a_media_kind() -> None:
    forbidden = {
        'text', 'lines', 'ocr', 'box', 'boxes', 'faces', 'face_id', 'bbox', 'favourite', 'pick',
        'rating', 'note', 'notes', 'media_kind', 'caption', 'keywords', 'image_path', 'storage_key',
        'source_identifier', 'folder', 'person_id',
        # what a face's expressions and the photo's focus grid are served as: never to a share (plan 17 section 3.7)
        'eyes_closed', 'smile', 'smiling', 'eyes', 'judged_faces', 'closed_faces', 'smiling_faces',
        'face_traits', 'focus', 'focus_grid', 'sharpness_grid', 'grid',
    }  # fmt: skip
    for model in (
        sharing_reads.SharedPhoto,
        sharing_reads.SharedPhotos,
        sharing_reads.SharedPhotoDetail,
        sharing_reads.SharedAlbum,
        sharing_reads.ShareActivityItem,
    ):
        assert not forbidden & _walk(model.model_json_schema(), set()), model.__name__


def test_the_walk_finds_a_score_name_in_a_nested_answer() -> None:
    from pydantic import BaseModel

    class Inner(BaseModel):
        smile: float

    class Outer(BaseModel):
        photos: list[Inner]

    assert 'smile' in _walk(Outer.model_json_schema(), set())


def test_the_words_a_frontend_needs_are_served() -> None:
    assert role_label('contributor') == 'Contributor'
    assert role_label('visitor') == 'Visitor'
    assert activity_sentence('like', 'Sam') == 'Sam liked a photo'
    assert activity_sentence('photos_added', 'Sam', 1) == 'Sam added a photo'
    assert activity_sentence('photos_added', 'Sam', 12) == 'Sam added 12 photos'
    assert 'turned off' in COMMENTS_OFF_WORDS
    for field in ('role_label', 'comments_off_sentence', 'comment_max_length'):
        assert field in sharing_reads.SharedAlbum.model_fields
    for field in ('alt', 'liked_by_me', 'comment_max_length'):
        assert field in sharing_reads.SharedPhotoDetail.model_fields
    assert 'sentence' in sharing_reads.ShareActivityItem.model_fields
    assert 'comments_off_sentence' in sharing_reads.ShareActivity.model_fields
