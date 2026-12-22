"""``GET /models/status`` serves sentences for statuses and a next step for a card that fails."""

from __future__ import annotations

from src.services.curation.model_status_words import SETTINGS_MODELS_PATH, attach_status_words


def _card(kind: str, status: str, **extra: object) -> dict[str, object]:
    return {'name': 'm', 'kind': kind, 'status': status, **extra}


def test_status_ids_become_words() -> None:
    cards = [
        _card('external', 'not_configured'),
        _card('frame_engine', 'ready'),
        _card('vlm', 'unprobed'),
        _card('frame_engine', 'not_installed', optional=True),
    ]
    attach_status_words(cards)
    assert [c['status_label'] for c in cards] == [
        'Not set up',
        'Ready',
        'Not yet tested',
        'Optional, not installed',
    ]


def test_a_vlm_card_says_a_status_the_models_page_serves_in_words() -> None:
    # the cards carry `unknown` for an endpoint nobody has tested and `unavailable` for one that
    # does not answer (not the registry's own `unprobed` / `unreachable`)
    cards = [_card('vlm', 'unknown'), _card('vlm', 'unavailable'), _card('vlm', 'ready')]
    attach_status_words(cards)
    assert [c['status_label'] for c in cards] == ['Not yet tested', 'Not reachable', 'Ready']


def test_a_segmenter_that_is_not_set_up_names_who_can_fix_it() -> None:
    (card,) = [_card('external', 'not_configured')]
    attach_status_words([card])
    assert 'Ask whoever installed this' in str(card['next_step'])
    assert card['next_step_path'] is None


def test_an_unreachable_vlm_links_to_the_models_settings() -> None:
    card = _card('vlm', 'unreachable')
    attach_status_words([card])
    assert card['next_step_path'] == SETTINGS_MODELS_PATH


def test_a_working_card_has_no_next_step() -> None:
    card = _card('frame_engine', 'ready')
    attach_status_words([card])
    assert card['next_step'] is None


def test_a_card_says_what_kind_of_service_it_is_in_words() -> None:
    cards = [_card('frame_engine', 'ready'), _card('vlm', 'ready'), _card('external', 'ready')]
    attach_status_words(cards)
    assert [c['kind_label'] for c in cards] == [
        'Model server',
        'Vision-language model',
        'Separate service',
    ]
