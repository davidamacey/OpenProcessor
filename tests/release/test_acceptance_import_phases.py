"""The dataset_import and combine acceptance phases against a fake HTTP server."""

from __future__ import annotations

import json

from tests.release.test_acceptance_run import SLUG, P, _happy_routes, by_name, run


def _classes(*names: str, deprecated: bool = False) -> dict:
    return {
        'classes': [
            {'class_id': i, 'class_name': n, 'deprecated': deprecated, 'hotkey_letter': None}
            for i, n in enumerate(names)
        ]
    }


def _extra_project_routes(routes: dict, *slugs: str) -> None:
    """POST /projects answers 202 `building`; a created slug reads 404 before, `building` on its
    first read after, then `active` (the index build runs in a job)."""
    made: dict[str, int] = {}
    gone: set[str] = set()

    def create(payload: str):
        made[json.loads(payload)['slug']] = 0
        return 202, {'project': {'status': 'building'}}

    def read(slug: str):
        def get(_payload: str):
            if slug not in made or slug in gone:
                return 404, {}
            made[slug] += 1
            return 200, {'status': 'building' if made[slug] == 1 else 'active'}

        return get

    def delete(slug: str):
        def remove(_payload: str):
            gone.add(slug)
            return 200, {}

        return remove

    routes[('POST', '/curation/projects')] = (202, create)
    for slug in slugs:
        routes[('GET', f'/curation/projects/{slug}')] = (200, read(slug))
        routes[('DELETE', f'/curation/projects/{slug}')] = (200, delete(slug))


def _import_routes(own: dict, *, fresh_classes: list[str]) -> dict:
    """A project API where the run's registry never changes on import and a fresh project gets
    ``fresh_classes`` (then loses them on undo)."""
    routes = _happy_routes()
    state = {'fresh_undone': False}
    routes[('GET', f'{P}/export/datasets')] = (
        200,
        {'datasets': [{'kind': 'yolo', 'export_name': 'v1'}], 'count': 1},
    )
    routes[('GET', f'{P}/classes')] = (200, own)
    for slug in (SLUG, f'{SLUG}-imp'):
        base = f'/curation/projects/{slug}/datasets'
        routes[('POST', f'{base}/preview')] = (
            200,
            {'blocking': False, 'import_key': 'k1', 'classes': [{'dataset_class': 'a'}]},
        )
        routes[('POST', f'{base}/imports')] = (
            202,
            {'import_id': f'imp-{slug}', 'status': 'running'},
        )
        routes[('GET', f'{base}/imports/imp-{slug}')] = (200, {'status': 'completed'})
    routes[('POST', f'{P}-imp/datasets/imports/imp-{SLUG}-imp/undo')] = (
        200,
        lambda payload: (state.update(fresh_undone='false' in payload) or 200, {'dry_run': True}),
    )
    routes[('GET', f'/curation/projects/{SLUG}-imp/classes')] = (
        200,
        lambda _p: (
            200,
            _classes(*fresh_classes, deprecated=state['fresh_undone']),
        ),
    )
    _extra_project_routes(routes, f'{SLUG}-imp')
    return routes


def test_dataset_import_keeps_ids_and_creates_fresh_classes_by_name(fake, tmp_path):
    f = fake(_import_routes(_classes('car', 'person'), fresh_classes=['car', 'person']))
    proc, data = run(f, tmp_path, '--only', 'dataset_import')
    assert by_name(data)['dataset_import']['status'] == 'pass', proc.stdout + proc.stderr
    assert f.count('DELETE', f'/curation/projects/{SLUG}-imp') == 1, 'the throwaway is removed'
    assert 'WARNING: cleanup' not in proc.stderr, proc.stderr


def _create_suggestion_routes() -> tuple[dict, list[dict]]:
    """The fresh project's preview is blocked until the request carries the create choice."""
    routes = _import_routes(_classes('car', 'person'), fresh_classes=['car', 'person'])
    seen: list[dict] = []

    def preview(payload: str):
        body = json.loads(payload)
        seen.append(body)
        if body.get('mapping'):
            return 200, {
                'blocking': False,
                'import_key': 'k2',
                'classes': [{'dataset_class': 'car'}],
            }
        classes = [
            {'dataset_class': n, 'boxes': b, 'suggestion': {'action': 'create', 'class_name': n}}
            for n, b in (('car', 3), ('person', 2), ('empty', 0))
        ]
        return 200, {'blocking': True, 'import_key': 'k1', 'classes': classes}

    routes[('POST', f'/curation/projects/{SLUG}-imp/datasets/preview')] = (200, preview)
    return routes, seen


def test_dataset_import_chooses_create_for_suggested_new_classes(fake, tmp_path):
    routes, seen = _create_suggestion_routes()
    f = fake(routes)
    proc, data = run(f, tmp_path, '--only', 'dataset_import')
    assert by_name(data)['dataset_import']['status'] == 'pass', proc.stdout + proc.stderr
    assert seen[-1]['accept_suggestions'] is True
    assert seen[-1]['mapping'] == [
        {'dataset_class': n, 'action': 'create', 'new_class_name': n} for n in ('car', 'person')
    ]
    assert '2 classes chosen as create' in json.dumps(by_name(data)['dataset_import']['evidence'])


def test_dataset_import_names_the_export_never_a_server_path(fake, tmp_path):
    routes, seen = _create_suggestion_routes()
    own: list[dict] = []

    def own_preview(payload: str):
        own.append(json.loads(payload))
        return 200, {'blocking': False, 'import_key': 'k1', 'classes': []}

    routes[('POST', f'/curation/projects/{SLUG}/datasets/preview')] = (200, own_preview)
    proc, data = run(fake(routes), tmp_path, '--only', 'dataset_import')
    assert by_name(data)['dataset_import']['status'] == 'pass', proc.stdout + proc.stderr
    named = {'export': {'project': SLUG, 'profile_name': None, 'export_name': 'v1'}}
    # the run's own project and the fresh one both name the run's export, by the run's slug
    for body in (*own, *seen):
        assert body['source'] == {**named, 'format': 'auto'}
        assert 'path' not in body['source']


def test_dataset_import_sends_no_mapping_without_create_suggestions(fake, tmp_path):
    routes, seen = _create_suggestion_routes()

    def preview(payload: str):
        seen.append(json.loads(payload))
        return 200, {'blocking': False, 'import_key': 'k1', 'classes': []}

    routes[('POST', f'/curation/projects/{SLUG}-imp/datasets/preview')] = (200, preview)
    proc, data = run(fake(routes), tmp_path, '--only', 'dataset_import')
    assert by_name(data)['dataset_import']['status'] == 'pass', proc.stdout + proc.stderr
    assert seen
    assert all('mapping' not in b for b in seen)


def test_dataset_import_fails_when_a_class_the_export_never_had_appears(fake, tmp_path):
    f = fake(_import_routes(_classes('car', 'person'), fresh_classes=['car', 'bicycle']))
    _proc, data = run(f, tmp_path, '--only', 'dataset_import')
    ph = by_name(data)['dataset_import']
    assert ph['status'] == 'fail', data
    assert 'export' in ph['message']


def test_dataset_import_fails_when_importing_changes_the_runs_registry(fake, tmp_path):
    seen = {'n': 0}

    def classes(_payload):
        seen['n'] += 1
        return 200, _classes('car', 'person') if seen['n'] == 1 else _classes('car', 'person', 'x')

    routes = _import_routes(_classes('car'), fresh_classes=['car'])
    routes[('GET', f'{P}/classes')] = (200, classes)
    _proc, data = run(fake(routes), tmp_path, '--only', 'dataset_import')
    ph = by_name(data)['dataset_import']
    assert ph['status'] == 'fail', data
    assert 'changed its classes' in ph['message']


def test_dataset_import_skips_without_an_export(fake, tmp_path):
    routes = _import_routes(_classes('car'), fresh_classes=['car'])
    routes[('GET', f'{P}/export/datasets')] = (200, {'datasets': [], 'count': 0})
    _proc, data = run(fake(routes), tmp_path, '--only', 'dataset_import')
    assert by_name(data)['dataset_import']['status'] == 'skip', data


def _combine_routes(*, target_classes: list[str], preview_classes: list[str] | None = None) -> dict:
    second = f'{SLUG}-src2'
    routes = _import_routes(_classes('car', 'person'), fresh_classes=[])
    _extra_project_routes(routes, f'{SLUG}-imp', second, f'{SLUG}-combined')
    routes[('GET', f'/curation/projects/{second}/classes')] = (200, _classes('car', 'person'))
    base = f'/curation/projects/{second}/datasets'
    routes[('POST', f'{base}/preview')] = (
        200,
        {'blocking': False, 'import_key': 'k2', 'classes': []},
    )
    routes[('POST', f'{base}/imports')] = (202, {'import_id': 'imp2'})
    routes[('GET', f'{base}/imports/imp2')] = (200, {'status': 'completed'})
    routes[('POST', '/curation/projects/combine/preview')] = (
        200,
        {
            'ok': True,
            'preview_sha': 's1',
            'suggested_mapping': {'a': []},
            'target': {
                'classes': [
                    {'id': i, 'name': n}
                    for i, n in enumerate(
                        target_classes if preview_classes is None else preview_classes
                    )
                ]
            },
        },
    )
    routes[('POST', '/curation/projects/combine')] = (202, {'job_id': 'cj', 'target': 't'})
    routes[('GET', '/curation/projects/combine/cj')] = (200, {'status': 'completed'})
    routes[('GET', f'/curation/projects/{SLUG}-combined/classes')] = (
        200,
        _classes(*target_classes),
    )
    routes[('GET', f'/curation/projects/{SLUG}-combined/stats')] = (200, {'counts': {'items': 4}})
    return routes


def test_combine_unions_the_sources_classes_by_name_and_leaves_them_alone(fake, tmp_path):
    f = fake(_combine_routes(target_classes=['car', 'person']))
    proc, data = run(f, tmp_path, '--only', 'combine')
    assert by_name(data)['combine']['status'] == 'pass', proc.stdout + proc.stderr
    assert f.count('DELETE', f'/curation/projects/{SLUG}-combined') == 1
    assert f.count('DELETE', f'/curation/projects/{SLUG}-src2') == 1


def test_combine_passes_when_the_registry_equals_the_previews_classes_not_the_union(fake, tmp_path):
    f = fake(_combine_routes(target_classes=['car'], preview_classes=['car']))
    proc, data = run(f, tmp_path, '--only', 'combine')
    assert by_name(data)['combine']['status'] == 'pass', proc.stdout + proc.stderr


def test_combine_fails_when_the_target_misses_a_source_class(fake, tmp_path):
    f = fake(_combine_routes(target_classes=['car'], preview_classes=['car', 'person']))
    _proc, data = run(f, tmp_path, '--only', 'combine')
    ph = by_name(data)['combine']
    assert ph['status'] == 'fail', data
    assert 'preview' in ph['message']


_MAPPING = {
    'a': [
        {
            'dataset_class': 'car',
            'action': 'create',
            'class_id': None,
            'new_class_name': 'car',
            'new_class_group': None,
        }
    ]
}


def _preview_sequence(routes: dict, answers: list[dict], seen: list[dict]) -> None:
    def preview(payload: str):
        seen.append(json.loads(payload))
        return 200, answers[min(len(seen), len(answers)) - 1]

    routes[('POST', '/curation/projects/combine/preview')] = (200, preview)


def test_combine_previews_again_with_the_suggested_mapping_when_the_first_is_refused(
    fake, tmp_path
):
    routes = _combine_routes(target_classes=['car', 'person'])
    seen: list[dict] = []
    _preview_sequence(
        routes,
        [
            {
                'ok': False,
                'preview_sha': 'old',
                'suggested_mapping': _MAPPING,
                'errors': [{'code': 'unmapped_class'}],
            },
            {
                'ok': True,
                'preview_sha': 'new',
                'suggested_mapping': _MAPPING,
                'target': {'classes': [{'id': 0, 'name': 'car'}, {'id': 1, 'name': 'person'}]},
            },
        ],
        seen,
    )
    real: list[dict] = []

    def combine(payload: str):
        real.append(json.loads(payload))
        return 202, {'job_id': 'cj', 'target': 't'}

    routes[('POST', '/curation/projects/combine')] = (202, combine)
    proc, data = run(fake(routes), tmp_path, '--only', 'combine')
    assert by_name(data)['combine']['status'] == 'pass', proc.stdout + proc.stderr
    assert 'class_mapping' not in seen[0]
    assert seen[1]['class_mapping'] == _MAPPING
    assert real[0]['class_mapping'] == _MAPPING
    assert real[0]['expected_preview_sha'] == 'new'


def test_combine_fails_when_the_preview_with_the_mapping_is_still_refused(fake, tmp_path):
    routes = _combine_routes(target_classes=['car', 'person'])
    refused = {'ok': False, 'preview_sha': 'x', 'suggested_mapping': _MAPPING}
    _preview_sequence(routes, [refused, refused], [])
    _proc, data = run(fake(routes), tmp_path, '--only', 'combine')
    ph = by_name(data)['combine']
    assert ph['status'] == 'fail', data
    assert 'refused' in ph['message'], data


def test_combine_previews_once_when_the_first_preview_is_ok(fake, tmp_path):
    routes = _combine_routes(target_classes=['car', 'person'])
    seen: list[dict] = []
    _preview_sequence(
        routes,
        [
            {
                'ok': True,
                'preview_sha': 's1',
                'suggested_mapping': _MAPPING,
                'target': {'classes': [{'id': 0, 'name': 'car'}, {'id': 1, 'name': 'person'}]},
            }
        ],
        seen,
    )
    f = fake(routes)
    _proc, data = run(f, tmp_path, '--only', 'combine')
    assert by_name(data)['combine']['status'] == 'pass', data
    assert len(seen) == 1
