/**
 * One way back, everywhere (UX rule 1): a page below a list has `back={backTo(...)}` on its
 * PageHeader, and anything else that goes back draws `BackButton`. No page makes a back link of
 * its own (a chevron or arrow icon, "Back to ..." or "All ..." text, a text link above the title),
 * and no page types the label of its back button: `backTo()` in `$lib/projectPaths` says it.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BACK_BUTTON = path.join('lib', 'components', 'ui', 'BackButton.svelte');
const SCREENS = [
  'lib/components/library/collections/AlbumPage.svelte',
  'lib/components/library/collections/SmartAlbumPage.svelte',
  'routes/p/[project]/library/tracks/[trackId]/+page.svelte',
  'routes/p/[project]/library/videos/[imageId]/+page.svelte',
  'lib/components/library/people/PersonScreen.svelte',
  'lib/components/library/calendar/EventDetail.svelte',
  'routes/projects/+page.svelte',
];

function svelteFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) return svelteFiles(full);
    return name.endsWith('.svelte') ? [full] : [];
  });
}

const FILES = svelteFiles(SRC).map((f) => ({
  rel: path.relative(SRC, f),
  code: readFileSync(f, 'utf-8'),
}));

/** A left arrow or chevron icon: a back link, unless it is a previous-item stepper. */
const ARROW = /(?:name|icon)="(?:arrow-left|chevron-left)"/;
/** Words of a back link in markup (an element's text), not a comment or a sentence about backing up. */
const BACK_WORDS =
  />\s*(?:Back\b(?! up)|Back to\b|All (?:albums|people|things|keywords|rules|stacks|groups|clusters|tracks|memories|smart albums)\b)/;
/** A back label typed in a page instead of read from `backTo()`. */
const TYPED_LABEL = /\bback(?:=\{\{|\s*=\s*\{)\s*label:/;

/** Files whose left arrow means "the previous one" in a list, a stepper or a carousel. */
const PREVIOUS_ARROWS: Record<string, string> = {
  'lib/components/library/viewer/PhotoViewer.svelte':
    'the filmstrip step to the previous photo',
  'lib/components/library/prints/PrintEditor.svelte': 'the previous page of the document',
  'lib/components/library/prints/PageActs.svelte': 'move the page earlier',
  'lib/components/library/exclusions/ExclusionReview.svelte':
    'the previous photo of the review',
  'lib/components/library/people/SuggestionReview.svelte':
    'the previous face of the review',
  'lib/components/review/ReviewSlotPanel.svelte': 'step back one review decision',
  'lib/components/ScrollStrip.svelte': 'scroll the strip',
  'lib/components/sharing/link/LinkViewer.svelte': 'the previous photo of a shared link',
  'lib/components/sharing/recipient/SharedViewer.svelte': 'the previous photo of a share',
  'lib/components/sharing/recipient/SharedTile.svelte': 'the previous photo in a tile',
  'lib/components/ui/Lightbox.svelte': 'the previous image of the lightbox',
  'lib/components/clusters/ClusterScopeHeader.svelte': 'the previous cluster',
};

/** Files with "Back" in a button that is a step inside a dialog or an act, not a way out of a page. */
const BACK_WORDS_OK: Record<string, string> = {
  'lib/components/library/LibraryHomeLink.svelte':
    "an empty page's one next step, a Button",
  'lib/components/library/collections/AlbumPage.svelte':
    "the Favourites empty page's next step",
  'lib/components/library/send/SendToProjectDialog.svelte': 'a step of the dialog',
  'lib/components/labelOps/LabelOpDialog.svelte': 'a step of the dialog',
  'lib/components/config/ConfigViewingBanner.svelte':
    'leaves an old revision for the latest',
  'lib/components/library/bundles/VersionToggle.svelte':
    'switches the shown version of a photo',
  'lib/components/sharing/recipient/ContributeDialog.svelte': 'a step of the dialog',
};

describe('back links', () => {
  it.each(SCREENS)('%s uses the PageHeader back and draws no link of its own', (rel) => {
    const code = readFileSync(path.join(SRC, rel), 'utf-8');
    expect(code).toMatch(/\bback[=:{ ]/);
    expect(code).not.toContain('name="arrow-left"');
    // an empty track's "Show all tracks" is the empty state's next step, not a back link
    expect(code).not.toMatch(/data-testid="(?!track-empty-back")[a-z-]*-back"/);
  });

  it('the patterns catch each hand-made spelling (negative control)', () => {
    expect(ARROW.test('<Icon name="arrow-left" size={14} />All groups')).toBe(true);
    expect(ARROW.test('<Button icon="chevron-left" />')).toBe(true);
    expect(ARROW.test('<Icon name="arrow-right" />')).toBe(false);
    expect(BACK_WORDS.test('  >\n    Back to things')).toBe(true);
    expect(BACK_WORDS.test('<a class="btn">All rules</a>')).toBe(true);
    expect(BACK_WORDS.test('<span class="block">Back up on schedule</span>')).toBe(false);
    expect(TYPED_LABEL.test("back={{ label: 'Settings', href: x }}")).toBe(true);
    expect(TYPED_LABEL.test("const back = { label: 'All albums', href }")).toBe(true);
    expect(TYPED_LABEL.test("back={backTo('/settings')}")).toBe(false);
  });

  it('a left arrow or chevron is drawn only by BackButton or a previous-item stepper', () => {
    const offenders = FILES.filter(
      ({ rel, code }) =>
        rel !== BACK_BUTTON && ARROW.test(code) && !(rel in PREVIOUS_ARROWS),
    ).map(({ rel }) => rel);
    expect(offenders).toEqual([]);
  });

  it('every stepper in the allow-list still draws the arrow it is allowed for', () => {
    const stale = Object.keys(PREVIOUS_ARROWS).filter(
      (rel) => !FILES.some((f) => f.rel === rel && ARROW.test(f.code)),
    );
    expect(stale).toEqual([]);
  });

  it('"Back", "Back to" and "All <list>" are not the text of a link outside BackButton', () => {
    const offenders = FILES.filter(
      ({ rel, code }) =>
        rel !== BACK_BUTTON && BACK_WORDS.test(code) && !(rel in BACK_WORDS_OK),
    ).map(({ rel }) => rel);
    expect(offenders).toEqual([]);
  });

  it('every file allowed to say "Back" still does', () => {
    const stale = Object.keys(BACK_WORDS_OK).filter(
      (rel) => !FILES.some((f) => f.rel === rel && /\bBack\b/.test(f.code)),
    );
    expect(stale).toEqual([]);
  });

  it('no page types the label of its back button', () => {
    const offenders = FILES.filter(({ code }) => TYPED_LABEL.test(code)).map(
      ({ rel }) => rel,
    );
    expect(offenders).toEqual([]);
  });

  it('a back link is not a small text link above the title any more', () => {
    const offenders = FILES.filter(
      ({ rel, code }) =>
        rel !== 'lib/components/ui/BackButton.svelte' &&
        /class="link-meta[^"]*"[^>]*>\s*(?:Back|All)\b/.test(code),
    ).map(({ rel }) => rel);
    expect(offenders).toEqual([]);
  });
});
