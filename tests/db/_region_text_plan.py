"""The objects of 02d section 4 (revision 0007_region_text), written by hand from the plan.

Revision 0020 dropped the two group tables; what is listed is what the head holds.

``test_schema_matches_plan.py`` merges these sets into its exact comparisons.
"""

from __future__ import annotations


TABLES = {'region_text_runs'}

UNPROTECTED: set[str] = set()

UNIQUE_CONSTRAINTS = {'uq_region_text_runs_id_project_id'}

PARTIAL_INDEXES = {'uq_region_text_runs_open_pass'}

PLAIN_INDEXES = {'ix_region_text_runs_project'}

NULLS_NOT_DISTINCT = {'uq_region_text_runs_open_pass'}

NAMED_CHECKS = {'ck_region_text_runs_trigger', 'ck_region_text_runs_profile_pair'}

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

FOREIGN_KEYS = {
    ('region_text_runs', 'project_id', 'projects', 'c'),
    ('region_text_runs', 'job_id', 'jobs', 'n'),
    ('region_text_runs', 'profile_config_id', 'config_revisions', 'a'),
}  # fmt: skip
