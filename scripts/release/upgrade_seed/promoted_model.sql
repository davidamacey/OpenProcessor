-- The registry rows of a model promoted from a training run, as a 0.7.0 install holds them (acceptance upgrade seed).
--
-- 0.7.0 makes these only by a finished training run and a promote; the run needs a labelled set and a GPU, which the
-- upgrade check does not repay. The rows are what that pair leaves: a finished `train` job with its `training_runs`
-- row (the manifest names the checkpoint), a `promote` job whose params name the run, the `models` row and the live
-- `promotions` row. The upgrade reads them back through `src/services/training/model_registry.py::promoted_source`.
-- The caller sets four transaction-local settings first (a psql -v variable cannot reach a file read by the
-- database tests): op.scope = 'deployment', acc.slug (the owning project), acc.name (the served model name),
-- acc.ckpt (the checkpoint path inside the containers) and acc.classes (a JSON array of the class names).
-- tests/db/test_upgrade_from_release.py runs this file against the schema of v0.7.0 and reads the rows back.
WITH proj AS (
    SELECT id FROM projects WHERE slug = current_setting('acc.slug')
), train_job AS (
    INSERT INTO jobs (project_id, kind, queue, status, params, requested_by, max_queue_wait, finished_at)
    SELECT id, 'train', 'gpu_train', 'completed', '{}'::jsonb, 'acceptance', interval '1 day', now() FROM proj
    RETURNING id, project_id
), run AS (
    INSERT INTO training_runs (project_id, job_id, spec, class_names, family, base_model, artifact_prefix, manifest, finished_at)
    SELECT project_id, id, '{}'::jsonb,
           ARRAY(SELECT jsonb_array_elements_text(current_setting('acc.classes')::jsonb)),
           'yolo', 'yolo11s', 'training_runs/' || current_setting('acc.name'),
           jsonb_build_object('results', jsonb_build_object('checkpoint_path', current_setting('acc.ckpt'))), now()
    FROM train_job
    RETURNING id, project_id
), model AS (
    INSERT INTO models (project_id, name, version, origin, training_run_id, family, task, labels, artifact_storage_key, created_by)
    SELECT project_id, current_setting('acc.name'), 1, 'trained', id, 'yolo', 'detect',
           ARRAY(SELECT jsonb_array_elements_text(current_setting('acc.classes')::jsonb)),
           'models/' || current_setting('acc.name'), 'acceptance'
    FROM run
    RETURNING id, project_id
), promote_job AS (
    INSERT INTO jobs (project_id, kind, queue, status, params, requested_by, max_queue_wait, finished_at)
    SELECT t.project_id, 'promote', 'gpu_export', 'completed',
           jsonb_build_object('run_job_id', t.id::text), 'acceptance', interval '1 day', now()
    FROM train_job t
    RETURNING id
)
INSERT INTO promotions (project_id, model_id, triton_model_name, triton_version, job_id, promoted_by)
SELECT m.project_id, m.id, current_setting('acc.name'), 1, j.id, 'acceptance' FROM model m, promote_job j;
