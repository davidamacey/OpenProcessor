/**
 * The acts on exclusion rules. Turning a rule on or off, changing its level and adding a rule
 * apply at once, say what happened and offer Undo; a rule edit is written against the revision
 * on screen (the server answers 409 with its own sentence when the rule changed meanwhile).
 * Removing a rule and deciding candidates answer a recorded operation, so they go through the
 * library's `runAct` and its undo.
 */
import type {
  ExclusionCreated,
  ExclusionRule,
  LibrarySelection,
} from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import {
  decideExclusionCandidates,
  deleteExclusion,
  patchExclusion,
} from '$lib/api_libraryExclusions';
import { exclusionWords } from '$lib/components/library/exclusions/exclusionWords.svelte';
import { runAct } from '$lib/library/libraryActs';
import { toastStore } from '$stores/toast.svelte';

const UNDO_TTL_MS = 8000;

/** The selection a route that names its photos elsewhere ignores. */
const NO_SELECTION: LibrarySelection = { image_ids: null, filter: null, buckets: null };

/** Turns a rule on or off; the changed rule, or null when the server refused (its sentence is shown). */
export async function setRuleEnabled(
  rule: ExclusionRule,
  enabled: boolean,
): Promise<ExclusionRule | null> {
  try {
    const next = await patchExclusion(rule.rule_id, {
      enabled,
      expected_revision: rule.revision,
    });
    toastStore.push({
      kind: 'success',
      text: enabled
        ? `Rule for ${rule.subject_label} is on`
        : `Rule for ${rule.subject_label} is off`,
      ttl_ms: UNDO_TTL_MS,
      action: { label: 'Undo', run: () => void setRuleEnabled(next, !enabled) },
    });
    return next;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return null;
  }
}

/** Changes the level of a rule, with Undo back to the level it had. */
export async function setRuleLevel(
  rule: ExclusionRule,
  level: string,
): Promise<ExclusionRule | null> {
  try {
    const next = await patchExclusion(rule.rule_id, {
      level,
      expected_revision: rule.revision,
    });
    toastStore.push({
      kind: 'success',
      text: `Rule for ${rule.subject_label} now says ${exclusionWords.level(level)}`,
      ttl_ms: UNDO_TTL_MS,
      action: { label: 'Undo', run: () => void setRuleLevel(next, rule.level) },
    });
    return next;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return null;
  }
}

/** Saves the note of a rule (an empty note clears it). */
export async function saveRuleNote(
  rule: ExclusionRule,
  note: string,
): Promise<ExclusionRule | null> {
  try {
    const next = await patchExclusion(rule.rule_id, {
      note: note.trim() || null,
      expected_revision: rule.revision,
    });
    toastStore.success('Note saved');
    return next;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return null;
  }
}

/** Says a rule was added, and offers Undo (which removes it again). */
export function announceRuleAdded(
  created: ExclusionCreated,
  onchanged: () => void,
): void {
  const label = created.rule.subject_label;
  toastStore.push({
    kind: 'success',
    text: created.sweep_job_id
      ? `Rule for ${label} added. Your photos are being looked through now.`
      : `Rule for ${label} added`,
    ttl_ms: UNDO_TTL_MS,
    action: {
      label: 'Undo',
      run: () =>
        void deleteExclusion(created.rule.rule_id)
          .then(() => toastStore.success('Undone'))
          .catch((e: unknown) => toastStore.error(apiErrorText(e)))
          .finally(onchanged),
    },
  });
  if (created.identity_note) toastStore.warn(created.identity_note);
}

/** Removes a rule: what it left out comes back on the next read; Undo puts the rule back. */
export function removeRule(rule: ExclusionRule, onchanged: () => void): Promise<boolean> {
  return runAct(
    {
      write: () => deleteExclusion(rule.rule_id),
      done: (photos) => `Rule for ${rule.subject_label} removed, ${photos} back in view`,
    },
    [NO_SELECTION],
    onchanged,
  );
}

export type Decision = 'forced' | 'released';

/** Keeps photos under the rule (`forced`) or lets them go (`released`), with Undo. */
export function decideCandidates(
  ruleId: string,
  imageIds: string[],
  decision: Decision,
  onchanged: () => void,
): Promise<boolean> {
  return runAct(
    {
      write: () => decideExclusionCandidates(ruleId, { image_ids: imageIds, decision }),
      done: (photos) =>
        decision === 'forced'
          ? `${photos} kept under the rule`
          : `${photos} let go of the rule`,
    },
    [NO_SELECTION],
    onchanged,
  );
}
