import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import OutboundList from './OutboundList.svelte';

const getOutbound = vi.fn();
vi.mock('$lib/api_libraryRunning', () => ({
  getOutbound: (...a: unknown[]) => getOutbound(...a),
}));
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const entry = (id: string, state: string, over: Record<string, unknown> = {}) => ({
  entry_id: id,
  label: `Label ${id}`,
  sends: `Sends ${id}.`,
  state,
  state_label: `State of ${state}`,
  scope: 'deployment',
  scope_label: 'Everywhere served',
  setting: 'OP_X',
  where_to_change: `Change ${id} in the file.`,
  ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  setScopedPrefix('/curation/projects/p');
});

describe('OutboundList', () => {
  it('shows one row per served entry with its served words', async () => {
    getOutbound.mockResolvedValue({
      entries: [entry('a', 'on'), entry('b', 'off'), entry('c', 'not_configured')],
      sentence: 'Nothing else leaves this host.',
    });
    const el = mountUi(OutboundList);
    await settle();
    expect(el.querySelectorAll('[data-testid="outbound-entry"]').length).toBe(3);
    expect(el.textContent).toContain('Sends a.');
    expect(el.textContent).toContain('Change b in the file.');
    expect(el.textContent).toContain('Nothing else leaves this host.');
  });

  it('writes the state and the scope with the words the server serves', async () => {
    getOutbound.mockResolvedValue({
      entries: [entry('a', 'on'), entry('c', 'not_configured')],
      sentence: 'Nothing else leaves this host.',
    });
    const el = mountUi(OutboundList);
    await settle();
    const rows = [...el.querySelectorAll('[data-testid="outbound-entry"]')].map(
      (r) => r.textContent!,
    );
    expect(rows[0]).toContain('State of on');
    expect(rows[1]).toContain('State of not_configured');
    expect(rows[0]).toContain('Everywhere served');
    expect(rows[0]).not.toContain('This whole server');
  });

  it('says the served sentence once when there is no place to list', async () => {
    getOutbound.mockResolvedValue({ entries: [], sentence: 'Nothing is sent away.' });
    const el = mountUi(OutboundList);
    await settle();
    expect(el.textContent!.match(/Nothing is sent away\./g)).toHaveLength(1);
  });

  it('shows the served failure', async () => {
    getOutbound.mockRejectedValue(new Error('The list could not be read.'));
    const el = mountUi(OutboundList);
    await settle();
    expect(el.textContent).toContain('The list could not be read.');
  });
});
