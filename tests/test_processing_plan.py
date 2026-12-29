"""Processing-plan resolution (#67 P1): pure rules, no I/O.

One case per reason code, the default plan per route, the faces-off switch, class-name
normalization of ``if_detected``, and properties over every subset of the vocabulary.
"""

from __future__ import annotations

from itertools import combinations

import pytest

from src.domain.processing_plan import (
    ALLOWED,
    BRANCHES,
    CONDITIONAL,
    DEFAULT,
    REQUIRES,
    REQUIRES_ANY,
    PlanError,
    PlanRequest,
    RouteKey,
    resolve,
)


ROUTES: tuple[RouteKey, ...] = (
    'analyze',
    'analyze_batch',
    'library_ingest',
    'curation_ingest',
)


def _plan(route: RouteKey, *branches: str, when: dict[str, list[str]] | None = None):
    return resolve(route, PlanRequest(branches, when or {}), faces_enabled=True)


def _reason(route: RouteKey, *branches: str, when=None, faces_enabled: bool = True) -> PlanError:
    with pytest.raises(PlanError) as err:
        resolve(route, PlanRequest(branches, when or {}), faces_enabled=faces_enabled)
    return err.value


class TestReasonCodes:
    def test_unknown_branch(self) -> None:
        err = _reason('analyze', 'detect', 'segment')
        assert (err.reason, err.branch) == ('unknown_branch', 'segment')

    def test_empty_plan(self) -> None:
        assert _reason('analyze').reason == 'empty_plan'

    def test_duplicate_branch(self) -> None:
        err = _reason('analyze', 'detect', 'faces', 'detect')
        assert (err.reason, err.branch) == ('duplicate_branch', 'detect')

    @pytest.mark.parametrize(
        ('route', 'branch'),
        [
            ('analyze', 'region'),
            ('analyze_batch', 'region'),
            ('curation_ingest', 'ocr'),
            ('curation_ingest', 'signals'),
        ],
    )
    def test_branch_not_supported_names_the_branch(self, route: RouteKey, branch: str) -> None:
        # Ask for the branch together with whatever it needs so only the route is at fault.
        needs = {'face_embed': ('faces',), 'region': ('detect',)}
        err = _reason(route, branch, *needs.get(branch, ()))
        assert (err.reason, err.branch) == ('branch_not_supported', branch)

    @pytest.mark.parametrize(
        ('branches', 'missing'),
        [
            (('embed_crops',), 'detect'),
            (('embed_crops', 'embed_frame'), 'detect'),
            (('face_embed',), 'faces'),
            (('region',), 'detect'),
        ],
    )
    def test_missing_dependency_is_refused_not_added(
        self, branches: tuple[str, ...], missing: str
    ) -> None:
        route: RouteKey = 'curation_ingest' if branches == ('region',) else 'library_ingest'
        err = _reason(route, *branches)
        assert (err.reason, err.branch) == ('missing_dependency', missing)

    def test_embed_crops_is_met_by_pose_alone_on_the_ingest_routes(self) -> None:
        assert _plan('library_ingest', 'pose', 'embed_crops').branches == ('pose', 'embed_crops')
        assert _plan('curation_ingest', 'pose', 'embed_crops').branches == ('pose', 'embed_crops')
        err = _reason('analyze', 'embed_crops')
        assert (err.reason, err.branch) == ('missing_dependency', 'detect')

    def test_condition_on_an_unconditional_branch(self) -> None:
        err = _reason('analyze', 'detect', 'embed_frame', when={'embed_frame': ['car']})
        assert (err.reason, err.branch) == ('condition_on_unconditional', 'embed_frame')

    def test_condition_on_a_branch_not_in_the_plan(self) -> None:
        err = _reason('analyze', 'detect', when={'ocr': ['car']})
        assert err.reason == 'condition_on_unconditional'

    def test_condition_needs_detect(self) -> None:
        err = _reason('analyze', 'ocr', when={'ocr': ['car']})
        assert (err.reason, err.branch) == ('missing_dependency', 'detect')

    def test_condition_with_no_usable_class_name(self) -> None:
        err = _reason('analyze', 'detect', 'ocr', when={'ocr': ['', '  ']})
        assert (err.reason, err.branch) == ('empty_condition', 'ocr')

    def test_curation_without_a_plan_is_refused(self) -> None:
        with pytest.raises(PlanError) as err:
            resolve('curation_ingest', None, faces_enabled=True)
        assert err.value.reason == 'plan_required'


class TestFacesSwitch:
    @pytest.mark.parametrize('branches', [('faces',), ('faces', 'face_embed')])
    def test_explicit_faces_are_refused_when_off(self, branches: tuple[str, ...]) -> None:
        err = _reason('analyze', *branches, faces_enabled=False)
        assert (err.reason, err.branch) == ('faces_disabled', 'faces')

    def test_face_embed_alone_names_face_embed_first_only_if_faces_is_absent(self) -> None:
        err = _reason('analyze', 'face_embed', faces_enabled=False)
        assert (err.reason, err.branch) == ('faces_disabled', 'face_embed')

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_default_plan_omits_the_face_branches_when_off(self, route: RouteKey) -> None:
        plan = resolve(route, None, faces_enabled=False)
        assert 'faces' not in plan.branches
        assert 'face_embed' not in plan.branches
        assert plan.branches == tuple(b for b in DEFAULT[route] if b not in ('faces', 'face_embed'))

    def test_non_face_plan_resolves_when_off(self) -> None:
        plan = resolve('analyze', PlanRequest(['detect', 'ocr']), faces_enabled=False)
        assert plan.branches == ('detect', 'ocr')


class TestDefaults:
    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_default_plan_is_todays_chain(self, route: RouteKey) -> None:
        plan = resolve(route, None, faces_enabled=True)
        assert plan.branches == DEFAULT[route]

    def test_the_documented_chains(self) -> None:
        assert resolve('analyze', None, faces_enabled=True).key == 'detect+faces+ocr'
        assert resolve('analyze_batch', None, faces_enabled=True).key == 'detect+faces'

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_every_default_is_itself_a_valid_request(self, route: RouteKey) -> None:
        plan = resolve(route, PlanRequest(DEFAULT[route]), faces_enabled=True)
        assert plan.branches == DEFAULT[route]


class TestLibraryIngest:
    """``library_ingest``: what a library stores that a workspace does not."""

    def test_a_library_may_run_faces_text_and_signals(self) -> None:
        plan = _plan('library_ingest', 'signals', 'ocr', 'face_embed', 'faces', 'region', 'detect')
        assert plan.branches == ('detect', 'faces', 'face_embed', 'ocr', 'region', 'signals')

    def test_a_workspace_may_not(self) -> None:
        for branch in ('ocr', 'signals'):
            assert _reason('curation_ingest', branch).reason == 'branch_not_supported'
        # its faces answer its filters (stage ``face_traits``) and carry no identity vector
        assert _reason('curation_ingest', 'faces', 'face_embed').branch == 'face_embed'
        assert _reason('curation_ingest', 'faces', 'face_embed').reason == 'branch_not_supported'

    def test_a_detection_with_no_crop_vector_is_valid_for_a_library(self) -> None:
        assert _plan('library_ingest', 'detect').key == 'detect'

    def test_a_project_route_has_no_default_plan(self) -> None:
        for route in ('library_ingest', 'curation_ingest'):
            assert route not in DEFAULT
            with pytest.raises(PlanError) as err:
                resolve(route, None, faces_enabled=True)
            assert err.value.reason == 'plan_required'


class TestResolution:
    def test_canonical_order_and_key_ignore_request_order(self) -> None:
        a = _plan('analyze', 'ocr', 'faces', 'detect')
        b = _plan('analyze', 'detect', 'faces', 'ocr')
        assert a.branches == b.branches == ('detect', 'faces', 'ocr')
        assert a.key == b.key == 'detect+faces+ocr'

    def test_runs(self) -> None:
        plan = _plan('analyze', 'faces', 'face_embed')
        assert plan.runs('faces')
        assert not plan.runs('ocr')

    def test_if_detected_uses_the_shared_class_name_normalization(self) -> None:
        plan = _plan(
            'analyze', 'detect', 'ocr', when={'ocr': ['Traffic Light', 'traffic-light', 'CAR']}
        )
        assert plan.if_detected == {'ocr': ('car', 'traffic_light')}

    def test_unconditional_branches_carry_no_condition(self) -> None:
        plan = _plan('analyze', 'detect', 'faces', 'ocr', when={'ocr': ['car']})
        assert 'faces' not in plan.if_detected

    def test_a_plan_can_narrow_to_one_branch(self) -> None:
        assert _plan('analyze', 'faces', 'face_embed').key == 'faces+face_embed'


class TestProperties:
    """Over every subset of the vocabulary: PlanError, or a plan closed under REQUIRES."""

    @pytest.mark.parametrize('route', ROUTES)
    def test_every_subset(self, route: RouteKey) -> None:
        accepted = 0
        for size in range(1, len(BRANCHES) + 1):
            for subset in combinations(BRANCHES, size):
                try:
                    plan = resolve(route, PlanRequest(subset), faces_enabled=True)
                except PlanError:
                    continue
                accepted += 1
                assert set(plan.branches) == set(subset)
                assert set(plan.branches) <= ALLOWED[route]
                for branch in plan.branches:
                    assert set(REQUIRES.get(branch, ())) <= set(plan.branches)
                    group = REQUIRES_ANY.get(branch, ())
                    assert not group or set(group) & set(plan.branches)
                shuffled = resolve(route, PlanRequest(tuple(reversed(subset))), faces_enabled=True)
                assert shuffled.key == plan.key
        assert accepted > 0

    def test_conditional_branches_are_a_subset_of_the_vocabulary(self) -> None:
        assert set(BRANCHES) >= CONDITIONAL

    def test_every_route_has_an_allowlist_inside_the_vocabulary(self) -> None:
        assert set(ALLOWED) == set(ROUTES)
        for allowed in ALLOWED.values():
            assert allowed <= set(BRANCHES)


class TestPoseBranch:
    def test_pose_is_a_branch_after_the_detector_that_both_ingest_routes_allow(self) -> None:
        assert BRANCHES.index('pose') == BRANCHES.index('detect') + 1
        assert 'pose' in ALLOWED['library_ingest']
        assert 'pose' in ALLOWED['curation_ingest']

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_the_analyze_routes_refuse_it_naming_the_branch(self, route: RouteKey) -> None:
        err = _reason(route, 'pose')
        assert (err.reason, err.branch) == ('branch_not_supported', 'pose')

    @pytest.mark.parametrize('route', ['library_ingest', 'curation_ingest'])
    def test_an_ingest_route_runs_it_alone_or_beside_the_detector(self, route: RouteKey) -> None:
        assert _plan(route, 'pose').branches == ('pose',)
        assert _plan(route, 'pose', 'detect').branches == ('detect', 'pose')


class TestClassifyBranch:
    """The classifier over the detected boxes: it runs on the same crop list as the crop vectors."""

    def test_it_follows_the_crop_vectors_and_both_ingest_routes_allow_it(self) -> None:
        assert BRANCHES.index('classify_crops') == BRANCHES.index('embed_crops') + 1
        assert 'classify_crops' in ALLOWED['library_ingest']
        assert 'classify_crops' in ALLOWED['curation_ingest']

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_the_analyze_routes_refuse_it_naming_the_branch(self, route: RouteKey) -> None:
        err = _reason(route, 'detect', 'classify_crops')
        assert (err.reason, err.branch) == ('branch_not_supported', 'classify_crops')

    @pytest.mark.parametrize('route', ['library_ingest', 'curation_ingest'])
    def test_it_needs_the_boxes_of_the_detector_or_of_the_pose_model(self, route: RouteKey) -> None:
        assert _plan(route, 'detect', 'classify_crops').runs('classify_crops')
        assert _plan(route, 'pose', 'classify_crops').runs('classify_crops')
        err = _reason(route, 'classify_crops')
        assert (err.reason, err.branch) == ('missing_dependency', 'detect')


class TestObbBranch:
    """The rotated-box model: a box source beside the detector and the pose model."""

    def test_it_follows_the_pose_branch_and_both_ingest_routes_allow_it(self) -> None:
        assert BRANCHES.index('obb') == BRANCHES.index('pose') + 1
        assert 'obb' in ALLOWED['library_ingest']
        assert 'obb' in ALLOWED['curation_ingest']

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_the_analyze_routes_refuse_it_naming_the_branch(self, route: RouteKey) -> None:
        err = _reason(route, 'detect', 'obb')
        assert (err.reason, err.branch) == ('branch_not_supported', 'obb')

    @pytest.mark.parametrize('route', ['library_ingest', 'curation_ingest'])
    def test_the_stages_over_the_boxes_take_it_as_their_box_source(self, route: RouteKey) -> None:
        assert _plan(route, 'obb').runs('obb')
        assert _plan(route, 'obb', 'embed_crops').runs('embed_crops')
        assert _plan(route, 'obb', 'classify_crops').runs('classify_crops')


class TestExpressionsBranch:
    """The blink and smile scores (plan 17 section 3.7, item 1): a library ingest branch of the faces switch."""

    def test_a_library_ingest_may_run_it_beside_the_faces(self) -> None:
        plan = _plan('library_ingest', 'detect', 'faces', 'face_embed', 'expressions')
        assert plan.runs('expressions')
        assert plan.branches.index('face_embed') < plan.branches.index('expressions')

    @pytest.mark.parametrize('route', ['analyze', 'analyze_batch'])
    def test_a_route_that_stores_no_faces_refuses_it(self, route: RouteKey) -> None:
        err = _reason(route, 'detect', 'expressions')
        assert (err.reason, err.branch) == ('branch_not_supported', 'expressions')

    def test_a_workspace_takes_it_beside_faces_and_never_without_them(self) -> None:
        assert _plan('curation_ingest', 'detect', 'faces', 'expressions').branches == (
            'detect',
            'faces',
            'expressions',
        )
        err = _reason('curation_ingest', 'detect', 'expressions')
        assert (err.reason, err.branch) == ('missing_dependency', 'faces')

    def test_it_needs_the_faces(self) -> None:
        err = _reason('library_ingest', 'detect', 'expressions')
        assert (err.reason, err.branch) == ('missing_dependency', 'faces')

    def test_with_the_faces_switch_off_a_plan_naming_it_is_refused(self) -> None:
        err = _reason('library_ingest', 'detect', 'expressions', faces_enabled=False)
        assert (err.reason, err.branch) == ('faces_disabled', 'expressions')

    def test_it_is_one_of_the_face_branches_the_default_plan_leaves_out(self) -> None:
        from src.domain.processing_plan import FACE_BRANCHES

        assert 'expressions' in FACE_BRANCHES
