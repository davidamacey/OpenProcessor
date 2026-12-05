// Wire types of `GET /quality/readiness` (`DatasetReadiness` and its parts in
// `contracts/openapi/curation.json`, from `src/schemas/curation/quality.py`).

export type ReadinessSeverity = 'ok' | 'warn' | 'block';
export type ReadinessVerdict = 'ready' | 'warn' | 'blocked';

/** Where a check's work is: a project page and, for the Workspace, its address query. */
export interface ReadinessLink {
  /** `workspace`, `export`, `quality/audit` or `classes`. */
  section: string;
  /** The search string of the page address, without the `?`; null for none. */
  query: string | null;
  /** The act the link leads to, as the words of its button. */
  label: string;
}

export interface ReadinessClassRow {
  class_name: string;
  /** The name to show; `class_name` is the id. */
  display_name: string;
  count: number;
  precision?: number | null;
  ci_low?: number | null;
  ci_high?: number | null;
}

export interface ReadinessCheck {
  id: string;
  label: string;
  severity: ReadinessSeverity;
  message: string;
  count: number | null;
  /** `count` stopped at the server's counting cap: there are at least that many. */
  count_capped: boolean;
  link: ReadinessLink | null;
  classes: ReadinessClassRow[];
}

export interface ClassCoverage {
  class_name: string;
  /** The name to show; `class_name` is the id. */
  display_name: string;
  validated: number;
  machine_only: number;
  detector_only: number;
  test: number;
  /** Photos holding a checked object of the class an export can split (outside the test set). */
  photos: number;
}

export interface DatasetReadiness {
  verdict: ReadinessVerdict;
  checks: ReadinessCheck[];
  coverage: ClassCoverage[];
  /** The fewest photos a class needs for both a training and a validation example. */
  min_photos_per_class: number;
  computed_at: string;
}
