/**
 * The draft of a rule while it is edited: its pieces as the editor holds them, the check that it
 * is complete enough to preview and save, and the request body the server takes (a rule's id
 * and revision are in the path and the answer, never in the request).
 */
import type {
  Automation,
  AutomationAction,
  AutomationOption,
  LibraryRule,
} from '$contracts/ts/libraryWire';

export interface Draft {
  title: string;
  enabled: boolean;
  trigger: string;
  filter: LibraryRule;
  actions: AutomationAction[];
}

export function newAction(kind: string): AutomationAction {
  return { kind, action_id: null, album_id: null, keyword: null };
}

/** A fresh draft starts on the first trigger and the first action the server lists. */
export function newDraft(
  filter: LibraryRule,
  options: { triggers: AutomationOption[]; actions: AutomationOption[] },
): Draft {
  return {
    title: '',
    enabled: true,
    trigger: options.triggers[0]!.kind,
    filter,
    actions: [newAction(options.actions[0]!.kind)],
  };
}

export function draftOf(rule: Automation): Draft {
  return {
    title: rule.title,
    enabled: rule.enabled,
    trigger: rule.trigger.kind,
    filter: rule.filter,
    actions: rule.actions.map((a) => ({ ...a })),
  };
}

/** An action carries what its kind needs and nothing else. */
export function withKind(action: AutomationAction, kind: string): AutomationAction {
  return { ...action, kind, album_id: null, keyword: null };
}

export function actionComplete(action: AutomationAction): boolean {
  if (action.kind === 'add_to_album') return !!action.album_id;
  if (action.kind === 'add_keyword') return !!action.keyword?.trim();
  return true;
}

export function bodyOf(draft: Draft): Automation {
  return {
    title: draft.title.trim(),
    enabled: draft.enabled,
    trigger: { kind: draft.trigger },
    filter: draft.filter,
    actions: draft.actions.map((a) => ({
      ...a,
      keyword: a.keyword === null ? null : a.keyword.trim(),
    })),
    rule_id: null,
    revision: null,
  };
}

/** The request body of an existing rule with `enabled` changed. */
export function withEnabled(rule: Automation, enabled: boolean): Automation {
  return { ...rule, enabled, rule_id: null, revision: null };
}

/** A new rule's id: the caller names it in the path. `randomUUID` needs a secure context. */
export function newRuleId(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6]! & 0x0f) | 0x40;
  b[8] = (b[8]! & 0x3f) | 0x80;
  const h = [...b].map((x) => x.toString(16).padStart(2, '0')).join('');
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}
