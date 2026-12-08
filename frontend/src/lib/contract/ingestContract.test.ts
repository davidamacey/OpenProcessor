/**
 * Ingest-specific contract checks against the vendored OpenAPI snapshot, beyond what the generic
 * `endpointCatalog.test.ts` path/method/query-param sweep already covers. The response and body
 * interfaces are generated from the contract (`$contracts/ts/curationWire`), so what is pinned here
 * is what they cannot say: the path lookup limit, the multipart field names (read from the recorded
 * upload requests) and the sentences for the served direct-upload rejection codes.
 */
import { describe, expect, it } from 'vitest';
import openapi from '$contracts/openapi/curation.json';
import uploadCasesJson from '$contracts/json/upload_validation_cases.json';
import { PATH_LOOKUP_MAX } from '$lib/ingest/ingestConfig';
import { DIRECT_REJECTION_TEXT } from '$lib/ingest/directUploadCopy';
import type { DirectUploadRejected } from '$contracts/ts/curationWire';

const uploadCases = uploadCasesJson as { requests: { parts?: { name: string }[] }[] };

type Schemas = Record<string, { properties?: Record<string, unknown> }>;
const schemas = (openapi as { components: { schemas: Schemas } }).components.schemas;

describe('ingest contract', () => {
  it('PATH_LOOKUP_MAX equals the vendored _PathLookupRequest.image_paths.maxItems', () => {
    const schema = schemas['_PathLookupRequest'] as {
      properties: { image_paths: { maxItems: number } };
    };
    expect(schema.properties.image_paths.maxItems).toBe(PATH_LOOKUP_MAX);
    expect(PATH_LOOKUP_MAX).toBe(10_000);
  });

  it('the upload multipart body field names are used by the recorded upload requests', () => {
    // The route is served by the Rust front, so no generated schema holds its body; the front's
    // receiver is tested against these recorded requests.
    const used = new Set(
      uploadCases.requests.flatMap((request) =>
        (request.parts ?? []).map((part) => part.name),
      ),
    );
    for (const name of ['images', 'image_paths', 'source']) {
      expect(used.has(name)).toBe(true);
    }
  });

  it('every served finish rejection code has its own sentence, never the bare code', () => {
    const served = (
      schemas['DirectUploadRejected'] as unknown as {
        properties: { error: { enum: string[] } };
      }
    ).properties.error.enum;
    expect(Object.keys(DIRECT_REJECTION_TEXT).sort()).toEqual([...served].sort());
    for (const code of served) {
      const text = DIRECT_REJECTION_TEXT[code as DirectUploadRejected['error']];
      expect(text.length).toBeGreaterThan(code.length);
      expect(text).not.toContain(code);
    }
  });
});
