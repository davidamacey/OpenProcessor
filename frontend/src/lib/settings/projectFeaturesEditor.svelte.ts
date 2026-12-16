/**
 * `/settings/features`: the draft of a project's features. It holds the served answer and the
 * person's edits; Save sends only the fields that differ, with the revision the answer carried.
 * Terms are edited one per line and sent as a list. The rules (bounds, term limits) are the
 * server's: a refusal is shown as served.
 */
import { apiErrorText } from '$lib/api_errors';
import { isSettingsRevisionConflict } from '$lib/api_settings';
import { getProjectFeatures, patchProjectFeatures } from '$lib/api_projectFeatures';
import type {
  ProjectFeatureValues,
  ProjectFeaturesAnswer,
} from '$lib/types_project_features';

type TermField = 'generic_terms' | 'non_object_terms';

export const linesToTerms = (text: string): string[] =>
  text
    .split('\n')
    .map((t) => t.trim())
    .filter(Boolean);

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export class FeaturesEditor {
  answer = $state<ProjectFeaturesAnswer | null>(null);
  draft = $state<ProjectFeatureValues | null>(null);
  /** The terms as typed (one per line), kept apart so a blank line being typed is not dropped. */
  text = $state<Record<TermField, string>>({ generic_terms: '', non_object_terms: '' });
  loading = $state(true);
  loadError = $state<unknown>(null);
  saving = $state(false);
  saveError = $state<string | null>(null);
  conflict = $state(false);
  #ctl: AbortController | null = null;

  /** The fields whose draft differs from the stored answer. */
  get changes(): Partial<ProjectFeatureValues> {
    const a = this.answer;
    const d = this.draft;
    if (!a || !d) return {};
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(d) as (keyof ProjectFeatureValues)[]) {
      const v = k === 'generic_terms' || k === 'non_object_terms' ? this.terms(k) : d[k];
      if (!same(v, a[k])) out[k] = v;
    }
    return out as Partial<ProjectFeatureValues>;
  }

  get dirty(): boolean {
    return Object.keys(this.changes).length > 0;
  }

  words(field: string): { label: string; help: string } {
    const w = this.answer?.settings.find((s) => s.field === field);
    return { label: w?.label ?? field, help: w?.help ?? '' };
  }

  terms(field: TermField): string[] {
    return linesToTerms(this.text[field]);
  }

  set<K extends keyof ProjectFeatureValues>(field: K, value: ProjectFeatureValues[K]) {
    if (this.draft) this.draft[field] = value;
  }

  async load(signal?: AbortSignal): Promise<void> {
    this.loading = true;
    this.loadError = null;
    try {
      this.adopt(await getProjectFeatures(signal));
    } catch (e) {
      if (!signal?.aborted) this.loadError = e;
    } finally {
      this.loading = false;
    }
  }

  async reload(): Promise<void> {
    this.#ctl?.abort();
    this.#ctl = new AbortController();
    this.conflict = false;
    this.saveError = null;
    await this.load(this.#ctl.signal);
  }

  discard(): void {
    if (this.answer) this.adopt(this.answer);
    this.saveError = null;
  }

  async save(): Promise<boolean> {
    const a = this.answer;
    if (!a || !this.dirty) return false;
    this.saving = true;
    this.saveError = null;
    try {
      this.adopt(
        await patchProjectFeatures({ expected_revision: a.revision, ...this.changes }),
      );
      return true;
    } catch (e) {
      this.conflict = isSettingsRevisionConflict(e);
      this.saveError = apiErrorText(e);
      return false;
    } finally {
      this.saving = false;
    }
  }

  dispose(): void {
    this.#ctl?.abort();
  }

  private adopt(a: ProjectFeaturesAnswer): void {
    this.answer = a;
    this.draft = {
      scores: a.scores,
      semantic_search: a.semantic_search,
      viz_projection: a.viz_projection,
      select_diverse: a.select_diverse,
      generic_terms: a.generic_terms,
      non_object_terms: a.non_object_terms,
      probe_actionable_min_confidence: a.probe_actionable_min_confidence,
    };
    this.text = {
      generic_terms: a.generic_terms.join('\n'),
      non_object_terms: a.non_object_terms.join('\n'),
    };
  }
}
