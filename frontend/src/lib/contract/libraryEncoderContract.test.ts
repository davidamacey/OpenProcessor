/** The library encoder's wire: the schemas, the routes and the Idempotency-Key header, read from the vendored OpenAPI snapshot. */
import { describe, expect, it } from 'vitest';
import openapi from '$contracts/openapi/curation.json';
import type { EncoderProgress, LibraryEncoder } from '$contracts/ts/libraryWire';

type Schema = { properties?: Record<string, unknown>; enum?: string[] };
type Doc = {
  components: { schemas: Record<string, Schema> };
  paths: Record<string, Record<string, { parameters?: { name: string; in: string }[] }>>;
};
const doc = openapi as unknown as Doc;
const keysOf = (name: string): string[] =>
  Object.keys(doc.components.schemas[name]?.properties ?? {}).sort();

const ENCODER: Record<keyof LibraryEncoder, true> = {
  encoder: true,
  label: true,
  model: true,
  install_encoder: true,
  install_label: true,
  state: true,
  reason: true,
  progress: true,
  job_ids: true,
};
const PROGRESS: Record<keyof EncoderProgress, true> = { done: true, total: true };

describe('library encoder contract', () => {
  it('the types carry exactly the served properties', () => {
    expect(keysOf('LibraryEncoder')).toEqual(Object.keys(ENCODER).sort());
    expect(keysOf('EncoderProgress')).toEqual(Object.keys(PROGRESS).sort());
  });

  it('the routes exist with the methods the client uses', () => {
    const base = '/curation/projects/{project}/library/encoder';
    expect(Object.keys(doc.paths[base] ?? {})).toEqual(['get']);
    const post = doc.paths[`${base}/re_embed`]?.post;
    expect(post).toBeDefined();
    expect(
      post?.parameters?.some((p) => p.in === 'header' && p.name === 'Idempotency-Key'),
    ).toBe(true);
  });

  it('serves the four states the screen reads', () => {
    expect(doc.components.schemas['LibraryEncoder']?.properties?.['state']).toMatchObject(
      {
        enum: ['ready', 'switch_needed', 're_embedding', 'failed'],
      },
    );
  });
});
