/**
 * The face thumbnail route refuses a `size` outside its served range with a 422, which left the
 * "Same person?" screen without its large face. `faceSrc` is the one place that builds the address,
 * so it must keep inside the range the generated contract states.
 */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import { faceSrc, FACE_SIZE_MAX, FACE_SIZE_MIN } from '$lib/api_libraryPeople';

type Param = { name: string; schema?: { minimum?: number; maximum?: number } };
const operation = (
  spec as unknown as {
    paths: Record<string, { get: { parameters: Param[] } }>;
  }
).paths['/curation/projects/{project}/library/faces/{face_id}/thumbnail'].get;
const servedSize = operation.parameters.find((p) => p.name === 'size')!.schema!;

const sizeOf = (src: string) => Number(new URL(src, 'http://x').searchParams.get('size'));

describe('face thumbnail size', () => {
  it('states the range the contract serves', () => {
    expect(FACE_SIZE_MIN).toBe(servedSize.minimum);
    expect(FACE_SIZE_MAX).toBe(servedSize.maximum);
  });

  it('never asks for more than the route serves', () => {
    expect(sizeOf(faceSrc('/curation/projects/p/library/faces/f/thumbnail', 640))).toBe(
      servedSize.maximum,
    );
  });

  it('never asks for less than the route serves', () => {
    expect(sizeOf(faceSrc('/curation/projects/p/library/faces/f/thumbnail', 8))).toBe(
      servedSize.minimum,
    );
  });

  it('passes a size inside the range unchanged', () => {
    expect(sizeOf(faceSrc('/curation/projects/p/library/faces/f/thumbnail', 240))).toBe(
      240,
    );
  });
});
