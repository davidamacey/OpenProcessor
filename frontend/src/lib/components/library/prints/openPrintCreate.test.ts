import { describe, expect, it, vi } from 'vitest';
import { MAKE_PRINT_LABEL, openPrintCreate, printSource } from './openPrintCreate';

const seen: Array<Record<string, unknown>> = [];
vi.mock('./PrintCreateDialog.svelte', () => ({
  default: (_anchor: unknown, props: Record<string, unknown>) => {
    seen.push(props);
  },
}));

describe('openPrintCreate', () => {
  it('opens the create dialog with the source and its name filled', () => {
    const source = printSource({ memory_id: 'm1' });
    openPrintCreate(source, 'Lisbon');
    expect(seen.at(-1)).toMatchObject({ source, sourceTitle: 'Lisbon' });
    expect(typeof seen.at(-1)!.onclose).toBe('function');
  });

  it('names exactly one origin of the photos', () => {
    expect(printSource({ album_id: 'a1' })).toEqual({
      memory_id: null,
      album_id: 'a1',
      range: null,
      selection: null,
    });
  });

  it('words the act once', () => {
    expect(MAKE_PRINT_LABEL).toBe('Make a book or calendar');
  });
});
