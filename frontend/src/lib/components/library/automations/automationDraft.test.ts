import { describe, expect, it } from 'vitest';
import type { Automation } from '$contracts/ts/libraryWire';
import {
  actionComplete,
  bodyOf,
  draftOf,
  newAction,
  newDraft,
  newRuleId,
  withEnabled,
  withKind,
} from './automationDraft';

const rule: Automation = {
  title: 'Receipts',
  enabled: true,
  trigger: { kind: 'text_read' },
  filter: { match: 'all', rules: [] },
  actions: [{ kind: 'add_to_album', action_id: 'act-1', album_id: 'a1', keyword: null }],
  rule_id: 'r1',
  revision: 3,
};

describe('automationDraft', () => {
  it('needs an album for an album action and a keyword for a keyword action', () => {
    expect(actionComplete(newAction('add_to_album'))).toBe(false);
    expect(actionComplete({ ...newAction('add_to_album'), album_id: 'a1' })).toBe(true);
    expect(actionComplete(newAction('add_keyword'))).toBe(false);
    expect(actionComplete({ ...newAction('add_keyword'), keyword: '  ' })).toBe(false);
    expect(actionComplete({ ...newAction('add_keyword'), keyword: 'Paperwork' })).toBe(
      true,
    );
    expect(actionComplete(newAction('set_favourite'))).toBe(true);
  });

  it('drops what the old kind needed when the kind changes', () => {
    const changed = withKind({ ...newAction('add_to_album'), album_id: 'a1' }, 'archive');
    expect(changed).toMatchObject({ kind: 'archive', album_id: null, keyword: null });
  });

  it('keeps the action ids of a rule across an edit and leaves id and revision out of the request', () => {
    const body = bodyOf(draftOf(rule));
    expect(body.actions[0]!.action_id).toBe('act-1');
    expect(body.rule_id).toBeNull();
    expect(body.revision).toBeNull();
    expect(withEnabled(rule, false)).toMatchObject({
      enabled: false,
      rule_id: null,
      revision: null,
    });
  });

  it('starts a new rule with one action and no action id', () => {
    const draft = newDraft(
      { match: 'all', rules: [] },
      {
        triggers: [{ kind: 'ingested', label: 'When a photo is added', needs: null }],
        actions: [{ kind: 'archive', label: 'Archive', needs: null }],
      },
    );
    expect(draft.trigger).toBe('ingested');
    expect(draft.actions).toMatchObject([{ kind: 'archive' }]);
    expect(bodyOf(draft).actions[0]!.action_id).toBeNull();
  });

  it('makes a v4 id even where randomUUID is missing (a page on plain HTTP)', () => {
    const real = crypto.randomUUID;
    // simulating an insecure context
    (crypto as { randomUUID?: unknown }).randomUUID = undefined;
    try {
      expect(newRuleId()).toMatch(
        /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
      );
    } finally {
      crypto.randomUUID = real;
    }
  });
});
