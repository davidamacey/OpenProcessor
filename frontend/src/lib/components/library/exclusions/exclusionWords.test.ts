import { describe, expect, it, vi } from 'vitest';
import contract from '$contracts/openapi/library_models.json';
import {
  LEVEL_CODES,
  SUBJECT_KIND_CODES,
  exclusionWords,
  levelTone,
} from '$lib/components/library/exclusions/exclusionWords.svelte';

const { getExclusions } = vi.hoisted(() => ({ getExclusions: vi.fn() }));
vi.mock('$lib/api_libraryExclusions', () => ({ getExclusions }));

type Field = { enum?: string[] };
const schemas = contract.components.schemas as unknown as Record<
  string,
  { properties: Record<string, Field> }
>;

describe('the exclusion words', () => {
  it('branch on exactly the level and kind codes the contract names', () => {
    expect([...LEVEL_CODES]).toEqual(schemas.LevelWord.properties.value.enum);
    expect([...SUBJECT_KIND_CODES]).toEqual(schemas.KindWord.properties.value.enum);
  });

  it('show a code until the words arrive, then the served words, read once', async () => {
    getExclusions.mockRejectedValueOnce(new Error('offline'));
    await exclusionWords.ensure();
    expect(exclusionWords.level('hide')).toBe('hide');
    getExclusions.mockResolvedValueOnce({
      rules: [],
      options: {
        levels: [{ value: 'hide', label: 'Served hide', help: 'Served help.' }],
        subject_kinds: [{ value: 'album', label: 'Served album', help: 'Served.' }],
        evidence: [{ value: 'body', label: 'Served body' }],
        sweep_states: [{ value: 'failed', label: 'Served failed' }],
      },
    });
    await exclusionWords.ensure();
    await exclusionWords.ensure();
    expect(getExclusions).toHaveBeenCalledTimes(2);
    expect(exclusionWords.level('hide')).toBe('Served hide');
    expect(exclusionWords.levelHelp('hide')).toBe('Served help.');
    expect(exclusionWords.kind('album')).toBe('Served album');
    expect(exclusionWords.evidence('body')).toBe('Served body');
    expect(exclusionWords.sweepState('failed')).toBe('Served failed');
    expect(levelTone('hide')).toBe('danger');
    expect(levelTone('unknown')).toBe('neutral');
  });
});
