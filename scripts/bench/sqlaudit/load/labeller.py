"""The project labeller (weight 4): clusters, review, crops and labelling in a curation project (plan 18 section 6.3)."""

from __future__ import annotations

from scripts.bench.sqlaudit.load.steps import Persona, Step, get, post, put


STEPS = (
    # main path: the cluster cards and a cluster, its members, a batch label, review totals and a page
    get('{P}/classes', 8, main=True, harvest={'class_id': 'class_id'}),
    get(
        '{P}/clusters',
        8,
        main=True,
        params={'max_clusters': '40', 'per_cluster': '4'},
        harvest={'cluster_uid': 'cluster_uid'},
    ),
    get(
        '{P}/clusters/representatives',
        8,
        main=True,
        params={'max_clusters': '40', 'per_cluster': '4'},
        harvest={'crop_id': 'crop_id'},
    ),
    get('{P}/clusters/{cluster_uid}', 8, main=True, params={'per_cluster': '60'}),
    get('{P}/clusters/{cluster_uid}/facets', 8, main=True),
    get('{P}/crops', 8, main=True, params={'limit': '100'}, walk=2, harvest={'crop_id': 'crop_id'}),
    put(
        '{P}/crops/batch_label',
        8,
        main=True,
        starts=('op.jobs_a.label_op',),
        body={'class_id': '@class_id', 'crop_ids': '@crop_id*100'},
    ),
    get('{P}/review/tabs', 8, main=True),
    get(
        '{P}/review/{tab}', 8, main=True, params={'limit': '60'}, fixed={'tab': 'unlabeled'}, walk=1
    ),
    get('{P}/crops/{crop_id}', 8, main=True),
    # single label, exclude and undo, region and geometry edits, history
    put('{P}/crops/{crop_id}/label', 2, body={'class_id': '@class_id'}),
    post('{P}/crops/batch_exclude', 1, body={'crop_ids': '@crop_id*50'}),
    post(
        '{P}/crops/label/undo_batch',
        1,
        starts=('op.jobs_a.label_undo',),
        body={'crop_ids': '@crop_id*50'},
    ),
    get('{P}/crops/{crop_id}/history', 2),
    get('{P}/crops/{crop_id}/preview', 1),
    get('{P}/crops/{crop_id}/thumbnail', 2),
    get('{P}/crops/locate', 1, params={'crop_id': '@crop_id'}),
    get('{P}/regions', 1, params={'limit': '100'}),
    get('{P}/regions/clusters', 1),
    get('{P}/regions/statuses', 1),
    get('{P}/regions/vocabulary', 1),
    get('{P}/regions/suspected_false_positives', 1),
    get('{P}/regions/training_candidates', 1, params={'mode': 'detector_blind_spots'}),
    post(
        '{P}/review/new_class_proposals/resolve',
        1,
        starts=('op.b4_fanout.review_resolve_batch',),
        body={'label': 'load-class', 'create': True},
    ),
    get('{P}/review/new_class_proposals/summary', 1),
    get('{P}/review/raw_label_clusters', 1),
    get('{P}/review/unmatched_terms', 1),
    # near duplicates, classes, label operations
    get('{P}/near_duplicates/groups', 1, params={'level': 'near'}),
    get('{P}/near_duplicates/status', 1),
    get('{P}/classes/{class_id}/crops', 1, params={'limit': '100'}),
    get('{P}/class_sources', 1),
    get('{P}/label_ops', 1, params={'limit': '30'}),
    # search: text, an image, a similar crop; the core search and query routes
    get('{P}/search/text', 2, params={'q': 'red car'}),
    get('{P}/search/similar', 2, params={'crop_id': '@crop_id'}),
    Step('POST', '/search/text', 1, params={'text': 'red car', 'top_k': '20'}),
    get('/query/image/{image_id}', 1, harvest={'image_id': 'image_id'}),
    get('/query/duplicates', 1, params={'size': '20'}),
    get('/persons', 1, params={'limit': '50'}),
    # images, the image view, the table view
    get('{P}/images', 2, params={'limit': '60'}, harvest={'image_id': 'image_id'}),
    get('{P}/images/{image_id}', 2),
    get('{P}/images/locate', 1, params={'target_image_id': '@image_id'}),
    get('{P}/table', 1, params={'limit': '100'}),
    get('{P}/table/columns', 1),
    # statistics, cohorts, scores, quality, selection, projection
    get('{P}/map', 1),
    get('{P}/map/cells', 1, params={'zoom': '8'}),
    get('{P}/stats', 1),
    get('{P}/stats/classes', 1),
    get('{P}/stats/dataset', 1),
    get('{P}/detections/summary', 1),
    get('{P}/training_cohorts', 1),
    get('{P}/training_cohorts/summary', 1),
    get('{P}/scores/status', 1),
    get('{P}/scores/coverage', 1),
    get('{P}/quality/readiness', 1),
    get('{P}/select/status', 1),
    post('{P}/selection/summary', 1, body={'crop_ids': ['@crop_id']}),
    get('{P}/viz/projection', 1, params={'max_points': '5000'}),
    get('{P}/viz/projection/status', 1),
    post('{P}/export/yolo/preview', 1, body={}),
    get('{P}/training_set', 1),
    get('{P}/test_holdout/stats', 1),
)

PERSONA = Persona('project_labeller', weight=4, users=10, rate=4.5, steps=STEPS)
