import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import type { PhotoNeighbours, PictureRedaction } from '$contracts/ts/libraryWire';
import {
  MAX_NEIGHBOUR_REACH,
  around,
  covers,
  fill,
  heldFromRead,
  stripIds,
} from '$lib/library/neighbourWindow';

const LIST = Array.from({ length: 20 }, (_, i) => `p${i}`);

const served = (id: string) => `/t/${id}?c=${id}`;
const previewOf = (id: string) => `/p/${id}?c=${id}`;

/** What the route draws over each picture: p11 carries a face box, p12 is not settled, the rest nothing. */
const redactionOf = (id: string): PictureRedaction =>
  id === 'p11'
    ? {
        redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.3] }],
        redact_pending: false,
      }
    : { redact: [], redact_pending: id === 'p12' };
const own = (id: string) => ({ thumbnailUrl: served(id), redaction: redactionOf(id) });

/** What the route answers for `id` at `reach`, from the whole list. */
function serve(id: string, reach: number): PhotoNeighbours {
  const at = LIST.indexOf(id);
  return {
    before: LIST.slice(Math.max(0, at - reach), at).reverse(),
    after: LIST.slice(at + 1, at + 1 + reach),
    before_kinds: LIST.slice(Math.max(0, at - reach), at)
      .reverse()
      .map(() => 'photo'),
    after_kinds: LIST.slice(at + 1, at + 1 + reach).map(() => 'photo'),
    before_thumbnail_urls: LIST.slice(Math.max(0, at - reach), at)
      .reverse()
      .map(served),
    after_thumbnail_urls: LIST.slice(at + 1, at + 1 + reach).map(served),
    before_preview_urls: LIST.slice(Math.max(0, at - reach), at)
      .reverse()
      .map(previewOf),
    after_preview_urls: LIST.slice(at + 1, at + 1 + reach).map(previewOf),
    before_redactions: LIST.slice(Math.max(0, at - reach), at)
      .reverse()
      .map(redactionOf),
    after_redactions: LIST.slice(at + 1, at + 1 + reach).map(redactionOf),
    position: at,
    total: LIST.length,
    total_capped: false,
    total_unknown: false,
  };
}

describe('MAX_NEIGHBOUR_REACH', () => {
  it('is the maximum the generated contract allows for `reach`', () => {
    const paths = (
      spec as unknown as {
        paths: Record<
          string,
          { get?: { parameters?: { name: string; schema: unknown }[] } }
        >;
      }
    ).paths;
    const route = Object.keys(paths).find((p) =>
      p.endsWith('/library/photos/{image_id}/neighbours'),
    );
    const reach = paths[route!]!.get!.parameters!.find((p) => p.name === 'reach');
    expect(reach?.schema).toMatchObject({ minimum: 1, maximum: MAX_NEIGHBOUR_REACH });
  });
});

describe('heldFromRead', () => {
  it('holds the reach each side while the window is full', () => {
    expect(heldFromRead(serve('p10', 3), 3)).toMatchObject({ before: 3, after: 3 });
  });

  it('holds everything on a side where the list ended before the reach did', () => {
    expect(heldFromRead(serve('p1', 3), 3)).toMatchObject({ before: Infinity, after: 3 });
    expect(heldFromRead(serve('p19', 3), 3)).toMatchObject({
      before: 3,
      after: Infinity,
    });
  });

  it('covers a strip of its reach, and no wider one unless the list ended', () => {
    const middle = heldFromRead(serve('p10', 3), 3);
    expect(covers(middle, 3)).toBe(true);
    expect(covers(middle, 4)).toBe(false);
    // the start of the list is an edge, not a gap: nothing more is there to read
    expect(covers(heldFromRead(serve('p0', 3), 3), 3)).toBe(true);
    expect(covers(heldFromRead(serve('p0', 3), 3), 4)).toBe(false);
  });
});

describe('around', () => {
  it('answers a step inside the window as a read of that photo would, as far as it knows', () => {
    const read = heldFromRead(serve('p10', 3), 3);
    const next = around('p10', 'photo', own('p10'), read).get('p11')!;
    expect(next.n).toEqual({
      ...serve('p11', 2),
      before: ['p10', 'p9', 'p8', 'p7'],
      after: ['p12', 'p13'],
      before_kinds: ['photo', 'photo', 'photo', 'photo'],
      after_kinds: ['photo', 'photo'],
      before_thumbnail_urls: ['p10', 'p9', 'p8', 'p7'].map(served),
      after_thumbnail_urls: ['p12', 'p13'].map(served),
      // the preview of the photo the window was read for is not served: it is the one on screen
      before_preview_urls: ['', 'p9', 'p8', 'p7'].map((id) => (id ? previewOf(id) : '')),
      after_preview_urls: ['p12', 'p13'].map(previewOf),
      before_redactions: ['p10', 'p9', 'p8', 'p7'].map(redactionOf),
      after_redactions: ['p12', 'p13'].map(redactionOf),
    });
    expect(next).toMatchObject({ before: 4, after: 2 });
    expect(next.n.position).toBe(11);
    expect(around('p10', 'photo', own('p10'), read).get('p8')!.n.position).toBe(8);
  });

  it('slices the kinds with the ids and gives the photo read the kind it was given', () => {
    const read = heldFromRead(serve('p10', 2), 2);
    read.n.after_kinds = ['video', 'photo'];
    const next = around('p10', 'video', own('p10'), read).get('p11')!;
    expect(next.n.before).toEqual(['p10', 'p9', 'p8']);
    expect(next.n.before_kinds).toEqual(['video', 'photo', 'photo']);
    expect(next.n.after_kinds).toEqual(['photo']);
  });

  it('carries the totals and leaves the photo read out', () => {
    const got = around('p10', 'photo', own('p10'), heldFromRead(serve('p10', 2), 2));
    expect([...got.keys()].sort()).toEqual(['p11', 'p12', 'p8', 'p9']);
    expect(got.get('p9')!.n).toMatchObject({
      total: 20,
      total_capped: false,
      total_unknown: false,
    });
  });

  it('keeps a position it did not know unknown', () => {
    const read = heldFromRead({ ...serve('p10', 2), position: null }, 2);
    expect(around('p10', 'photo', own('p10'), read).get('p11')!.n.position).toBeNull();
  });

  it('keeps the edge of the list as an edge: a side the list ended on stays complete', () => {
    const read = heldFromRead(serve('p1', 3), 3);
    const stepped = around('p1', 'photo', own('p1'), read).get('p2')!;
    expect(stepped.before).toBe(Infinity);
    expect(stepped.n.before).toEqual(['p1', 'p0']);
  });

  it('has nothing for a photo outside every context', () => {
    const outside = { ...serve('p10', 3), before: [], after: [], position: null };
    expect(around('p99', 'photo', own('p99'), heldFromRead(outside, 3)).size).toBe(0);
  });

  it('fills a strip no better than its thinner side', () => {
    expect(fill({ n: serve('p10', 3), before: 3, after: Infinity })).toBe(3);
  });
});

describe('what is drawn over each picture of a window', () => {
  it('keeps the served redaction with its photo in every derived window, the photo read included', () => {
    const read = heldFromRead(serve('p10', 3), 3);
    const next = around('p10', 'photo', own('p10'), read).get('p11')!;
    expect(next.n.before_redactions).toEqual(next.n.before.map(redactionOf));
    expect(next.n.after_redactions).toEqual(next.n.after.map(redactionOf));
    const before = around('p10', 'photo', own('p10'), read).get('p9')!;
    expect(before.n.after_redactions).toEqual(
      ['p10', 'p11', 'p12', 'p13'].map(redactionOf),
    );
    expect(before.n.after_redactions[1]!.redact).toHaveLength(1);
    expect(before.n.after_redactions[2]!.redact_pending).toBe(true);
  });
});

describe('stripIds', () => {
  it('is the photo in the middle of at most reach photos each side, in list order', () => {
    expect(stripIds('p10', serve('p10', 5), 2)).toEqual([
      'p8',
      'p9',
      'p10',
      'p11',
      'p12',
    ]);
    expect(stripIds('p0', serve('p0', 5), 2)).toEqual(['p0', 'p1', 'p2']);
  });

  it('slices the served thumbnail urls with the ids, so each derived window keeps them aligned', () => {
    const read = heldFromRead(serve('p10', 3), 3);
    const next = around('p10', 'photo', own('p10'), read).get('p11')!;
    expect(next.n.before).toEqual(['p10', 'p9', 'p8', 'p7']);
    expect(next.n.before_thumbnail_urls).toEqual(next.n.before.map(served));
    expect(next.n.after_thumbnail_urls).toEqual(next.n.after.map(served));
  });
});
