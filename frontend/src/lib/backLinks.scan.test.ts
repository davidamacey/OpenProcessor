/**
 * One back-link pattern (UX rule 1): a page one level below a list hangs a `back` on its
 * PageHeader. These screens used to draw their own link (an arrow icon and a name, in a button
 * or a paragraph or the top bar); none may again.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCREENS = [
  'lib/components/library/collections/AlbumPage.svelte',
  'lib/components/library/collections/SmartAlbumPage.svelte',
  'routes/p/[project]/library/tracks/[trackId]/+page.svelte',
  'routes/p/[project]/library/videos/[imageId]/+page.svelte',
  'lib/components/library/people/PersonScreen.svelte',
  'lib/components/library/calendar/EventDetail.svelte',
  'routes/projects/+page.svelte',
];

describe('back links', () => {
  it.each(SCREENS)('%s uses the PageHeader back and draws no link of its own', (rel) => {
    const code = readFileSync(path.join(SRC, rel), 'utf-8');
    expect(code).toMatch(/\bback[=:{ ]/);
    expect(code).not.toContain('name="arrow-left"');
    // an empty track's "Show all tracks" is the empty state's next step, not a back link
    expect(code).not.toMatch(/data-testid="(?!track-empty-back")[a-z-]*-back"/);
  });
});
