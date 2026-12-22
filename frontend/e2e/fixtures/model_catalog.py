"""A served `GET /models/catalog` answer for the Models screen's stubbed tests, with names of
the public COCO set and a neutral widget detector."""

from __future__ import annotations

from typing import Any


UPLOADED = 'widgets_v1'
PLATE = 'plate_detector'
LOCKED = 'yolo26_small_trt'


def _model(name: str, display_name: str, **over: Any) -> dict[str, Any]:
    return {
        'name': name,
        'display_name': display_name,
        'kind': 'built_in',
        'group': 'library',
        'purpose': 'Finds faces in a photo.',
        'task': None,
        'stages': [{'stage': 'faces', 'label': 'Faces'}],
        'model_set': 'library_ingest',
        'project': None,
        'in_start_list': True,
        'on': True,
        'can_turn_off': True,
        'locked_reason': None,
        'built': True,
        'state': 'READY',
        'state_reason': None,
        'state_words': 'Loaded',
        'disk_mib': 17,
        'vram_mib': 343,
        'vram_source': 'engine_record',
        'vram_words': 'about 343 MiB',
        'last_used_at': None,
        'class_names': [],
        'conversion': None,
        'used_by': [],
        'used_by_more': 0,
        **over,
    }


def catalog(*, plate_on: bool = False, revision: int = 7) -> dict[str, Any]:
    return {
        'models': [
            _model('scrfd_10g_bnkps_uint8', 'Face detector'),
            _model(
                LOCKED,
                'Object detector (YOLO26 small)',
                purpose='Finds objects in every photo and video.',
                task='detect',
                stages=[{'stage': 'detect', 'label': 'Objects'}],
                can_turn_off=False,
                locked_reason='It is the item detector of this deployment.',
                vram_words='about 310 MiB',
            ),
            _model(
                'pe_crop_encoder',
                'Box vectors (PE-Core)',
                group='on_demand',
                purpose='One vector per object box, for clusters.',
                task='embed',
                stages=[{'stage': 'embed_crops', 'label': 'Box vectors'}],
                model_set='box_vectors',
                state='UNAVAILABLE',
                state_words='Not loaded',
                vram_words='about 785 MiB',
            ),
            _model(
                PLATE,
                'Plate detector',
                kind='add_on',
                group='add_ons',
                purpose='Finds number plates. You supply the model.',
                task='detect',
                stages=[{'stage': 'plates', 'label': 'Plate text'}],
                model_set='plates',
                on=plate_on,
                state='UNAVAILABLE',
                state_words='Not loaded',
                vram_mib=None,
                vram_source='unknown',
                vram_words='not measured yet',
            ),
            _model(
                UPLOADED,
                'widgets_v1',
                kind='uploaded',
                group='yours',
                purpose='Finds widgets and gadgets on the assembly belt.',
                task='detect',
                stages=[{'stage': 'detect', 'label': 'Objects'}],
                model_set='detectors',
                in_start_list=False,
                class_names=['widget', 'gadget', 'sprocket_with_a_rather_long_class_name'],
                used_by=[
                    {
                        'kind': 'ingest_profile',
                        'project': 'default',
                        'profile': 'belt',
                        'words': 'Ingest profile belt of the project default',
                    }
                ],
                used_by_more=2,
            ),
        ],
        'groups': [
            {
                'key': 'library',
                'title': 'Loaded together for the library',
                'help': 'These run on every new photo, so the engine holds them at the same time.',
            },
            {
                'key': 'on_demand',
                'title': 'Loaded when needed',
                'help': 'The engine loads these for the work that asks for them.',
            },
            {
                'key': 'add_ons',
                'title': 'Add-ons',
                'help': 'Extra models for special work. Some of them you supply yourself.',
            },
            {
                'key': 'yours',
                'title': 'Your detectors',
                'help': 'Detectors you uploaded or trained and promoted.',
            },
        ],
        'card': {
            'name': 'NVIDIA GeForce RTX 3060',
            'total_mib': 12288,
            'engine_mib': 4352,
            'reserve_mib': 1024,
            'free_for_models_mib': 6912,
            'words': 'Free for models before what other services on the card hold.',
            'services': [
                {
                    'name': 'segmenter',
                    'tier': 'segmenter',
                    'words': 'The segmenter also holds memory on this card.',
                }
            ],
        },
        'more_not_listed': False,
        'engine_reachable': True,
        'settings_revision': revision,
        'upload_words': (
            'Only YOLO object detectors can be uploaded. Embedding, face, OCR, classifier and '
            'segmenter models and plate readers cannot.'
        ),
        'applies_words': 'A change applies to jobs that start after it; a running job keeps its stages.',
    }
