/**
 * The library pane scrolls (`overflow-y-auto`), so a keyboard must be able to reach it: a screen
 * with nothing focusable in it (the outbound list) was otherwise unreachable (axe
 * `scrollable-region-focusable`).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const layout = readFileSync(
  path.join(path.dirname(fileURLToPath(import.meta.url)), '+layout.svelte'),
  'utf-8',
);

describe('the library layout', () => {
  it('gives the scrolling pane focus and a name', () => {
    const pane = layout.match(
      /<div[^>]*overflow-y-auto[^>]*data-testid="library-pane"[^>]*>/s,
    );
    expect(pane).not.toBeNull();
    expect(pane![0]).toContain('tabindex="0"');
    expect(pane![0]).toContain('aria-label="Library screen"');
  });

  it('opens the one live link of the library and closes it on leaving', () => {
    expect(layout).toContain('return startLibraryLive();');
  });

  it('positions the scrolling pane so hidden labels clip inside it', () => {
    const pane = layout.match(
      /<div[^>]*overflow-y-auto[^>]*data-testid="library-pane"[^>]*>/s,
    );
    expect(pane![0]).toMatch(/\brelative\b/);
  });

  it('has a History button in a toolbar above the pane, and opens the panel from it', () => {
    expect(layout).toMatch(/data-testid="library-history-button"/);
    expect(layout).toMatch(/icon="history"/);
    expect(layout).toMatch(/\{#if libraryHistory.open\}\s*<HistoryPanel/);
  });
});
