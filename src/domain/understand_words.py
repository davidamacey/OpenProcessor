"""The served sentences of the chapter that understands what a person types: chip labels, notes and
caveats, in the library's language.

Pure words, no logic. The lanes of the understood sentence, the question, the look-up and the
languages append their own sentences; the frontend shows these as served and fixes none.
"""

from __future__ import annotations


WORDS: dict[str, dict[str, object]] = {
    'en': {
        'unsure_note': (
            'Nothing here matched a person, place or date, so the words were searched as typed.'
        ),
        'or': ' or ',
        'rule_any': 'Advanced rule: {parts}',
        'rule_none': 'Advanced rule: without {parts}',
        'alternative': '{label} ({kind})',
        'place_alias': '{alias} ({region})',
        'kinds': {
            'person': 'person',
            'place': 'place',
            'date': 'date',
            'camera': 'camera',
            'album': 'album',
            'keyword': 'keyword',
            'class': 'object',
            'meaning': 'meaning',
            'rule': 'advanced rule',
        },
        'question': {
            'favourite': 'Favorites',
            'text': 'Text "{text}"',
            'media': {'video': 'Videos'},
        },
        'ask': {
            'job_label': 'Reading the question',
            'done': (
                'Read from the words of the question and what the library holds; no model was asked.'
            ),
            'off': 'Questions are off in the library settings, under Search.',
            'busy': 'Busy, try again.',
            'failed': 'The question could not be read. Try again.',
        },
        'to': ' to ',
        'lookup': {
            'job_label': 'Looking at this photo',
            'caveat': (
                'A model on this computer named this from the picture. It is often wrong, '
                'and the answer is not saved.'
            ),
            'refused': (
                'The active model does not run on this computer, so no picture is sent to it. '
                'Choose a model on this computer to use this.'
            ),
            'unavailable': 'No model is set up to look at pictures. Choose one in the model settings.',
            'busy': 'Busy, try again.',
            'failed': 'The model did not give an answer. Try again.',
        },
        'search_language': {
            'translated': 'Searched as "{english}", translated from {language}.',
            'not_chosen': (
                'This looks like {language}, which search does not understand yet, so the words '
                'were searched as typed. Turn it on in the library settings, under Search.'
            ),
            'off': 'Translation is off in the library settings, so the words were searched as typed.',
            'no_model': 'No model is set up to translate, so the words were searched as typed.',
            'not_json': (
                'The active model cannot answer in the form translation needs, so the words were '
                'searched as typed.'
            ),
            'not_on_host': (
                'The active model is not on this computer and translation is set to local, so the '
                'words were searched as typed.'
            ),
            'failed': 'The translation did not arrive in time, so the words were searched as typed.',
        },
        'months': [
            'Jan',
            'Feb',
            'Mar',
            'Apr',
            'May',
            'Jun',
            'Jul',
            'Aug',
            'Sep',
            'Oct',
            'Nov',
            'Dec',
        ],
    },
}
