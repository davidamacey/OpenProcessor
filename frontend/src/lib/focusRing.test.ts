/**
 * The global focus rule is not in a CSS layer, so a Tailwind `outline-offset-*` utility can never
 * beat it; a control that must keep its ring inside sets `--focus-offset` (the tab strip clips a
 * ring drawn outside the tab).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const here = path.dirname(fileURLToPath(import.meta.url));
const css = readFileSync(path.resolve(here, '../app.css'), 'utf-8');
const tabs = readFileSync(path.resolve(here, 'components/ui/Tabs.svelte'), 'utf-8');

describe('focus ring offset', () => {
  it('the global :focus-visible rule reads --focus-offset, defaulting to 2px', () => {
    expect(css).toMatch(
      /:focus-visible\s*\{[^}]*outline-offset:\s*var\(--focus-offset,\s*2px\)/,
    );
  });

  it('a tab keeps its ring inside by setting --focus-offset, not a utility that loses', () => {
    expect(tabs).toContain('[--focus-offset:-2px]');
    expect(tabs).not.toMatch(/-outline-offset-2/);
  });
});
