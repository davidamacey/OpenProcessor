/**
 * Ingest-specific contract checks against the vendored OpenAPI snapshot
 * (Ingest UI plan §B.3), beyond
 * what the generic `endpointCatalog.test.ts` path/method/query-param
 * sweep already covers: the `_PathLookupRequest.image_paths.maxItems`
 * value, the ingest response property sets, the `IngestItemStatus`
 * enum, and the multipart body's field names (read from the recorded upload requests).
 */
import { describe, expect, it } from 'vitest';
import openapi from '$contracts/openapi/curation.json';
import uploadCasesJson from '$contracts/json/upload_validation_cases.json';
import { PATH_LOOKUP_MAX } from '$lib/ingest/ingestConfig';
import { DIRECT_REJECTION_TEXT } from '$lib/ingest/directUploadCopy';
import type {
  BatchIngestResponse,
  BatchIngestSummary,
  DetectorError,
  DirectUploadFinishFile,
  DirectUploadFinishRequest,
  DirectUploadFinishResponse,
  DirectUploadMultipartFile,
  DirectUploadPostFile,
  DirectUploadRejected,
  DirectUploadSignFile,
  DirectUploadSignRequest,
  DirectUploadSignResponse,
  IngestImageResult,
  IngestItemStatus,
  RegionDependencyStatus,
  RegionDrain,
} from '$lib/types_ingest';

const uploadCases = uploadCasesJson as { requests: { parts?: { name: string }[] }[] };

type Schemas = Record<string, { properties?: Record<string, unknown> }>;
const schemas = (openapi as { components: { schemas: Schemas } }).components.schemas;

function keysOf(schemaName: string): string[] {
  const schema = schemas[schemaName];
  if (!schema?.properties) throw new Error(`schema not found: ${schemaName}`);
  return Object.keys(schema.properties).sort();
}

describe('ingest contract', () => {
  it('PATH_LOOKUP_MAX equals the vendored _PathLookupRequest.image_paths.maxItems', () => {
    const schema = schemas['_PathLookupRequest'] as {
      properties: { image_paths: { maxItems: number } };
    };
    expect(schema.properties.image_paths.maxItems).toBe(PATH_LOOKUP_MAX);
    expect(PATH_LOOKUP_MAX).toBe(10_000);
  });

  it('IngestImageResult (types_ingest.ts) has exactly the served IngestImageResponse properties', () => {
    const IMAGE_RESULT_KEYS = [
      'error',
      'error_kind',
      'image_id',
      'image_path',
      'imohash',
      'n_crops',
      'n_embed_failed',
      'n_embedded',
      'n_filtered',
      'n_not_embedded',
      'n_regions',
      'detector_errors',
      'source_identifier',
      'status',
    ] satisfies (keyof IngestImageResult)[];
    expect([...IMAGE_RESULT_KEYS].sort()).toEqual(keysOf('IngestImageResponse'));
  });

  it('DetectorError (types_ingest.ts) has exactly the served DetectorError properties', () => {
    const KEYS = ['detector', 'error', 'model'] satisfies (keyof DetectorError)[];
    expect([...KEYS].sort()).toEqual(keysOf('DetectorError'));
  });

  it('BatchIngestSummary (types_ingest.ts) has exactly the served BatchIngestSummaryResponse properties', () => {
    const SUMMARY_KEYS = [
      'successful',
      'duplicates',
      'failed',
      'crops_indexed',
      'n_embed_failed',
      'n_embedded',
      'n_filtered',
      'n_not_embedded',
      'detector_failures',
      'indexed_global',
      'indexed_vehicles',
      'indexed_people',
      'indexed_faces',
      'indexed_ocr',
      'near_duplicates',
    ] satisfies (keyof BatchIngestSummary)[];
    expect([...SUMMARY_KEYS].sort()).toEqual(keysOf('BatchIngestSummaryResponse'));
  });

  it('BatchIngestResponse (types_ingest.ts) has exactly the served BatchIngestResponse properties', () => {
    const RESPONSE_KEYS = [
      'status',
      'summary',
      'results',
    ] satisfies (keyof BatchIngestResponse)[];
    // The wire model is named apart from the core `BatchIngestResponse`: this
    // endpoint's response is the curation one.
    expect([...RESPONSE_KEYS].sort()).toEqual(keysOf('CurationBatchIngestResponse'));
  });

  it('RegionDependencyStatus (types_ingest.ts) has exactly the served properties', () => {
    const KEYS = [
      'role',
      'model',
      'ready',
      'detail',
      'unavailable_since',
    ] satisfies (keyof RegionDependencyStatus)[];
    expect([...KEYS].sort()).toEqual(keysOf('RegionDependencyStatusResponse'));
  });

  it('IngestImageResponse.status enum equals IngestItemStatus', () => {
    const schema = schemas['IngestImageResponse'] as {
      properties: { status: { enum: string[] } };
    };
    const served = [...schema.properties.status.enum].sort();
    const client: IngestItemStatus[] = ['success', 'duplicate', 'failed'];
    expect(served).toEqual([...client].sort());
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

  it('IngestConfig (types_ingest.ts) has exactly the served IngestConfigResponse shape', () => {
    const uploadKeys = keysOf('IngestUploadConfig');
    const batchKeys = keysOf('IngestBatchConfig');
    const drainKeys = keysOf('IngestRegionDrainConfig');
    expect(uploadKeys).toEqual(
      [
        'enabled',
        'max_images_per_request',
        'max_bytes_per_request',
        'accepted_extensions',
        'persists_bytes',
        'direct',
      ].sort(),
    );
    expect(batchKeys).toEqual(['enabled', 'max_items', 'source_roots'].sort());
    expect(drainKeys).toEqual(['poll_interval_s', 'stable_polls'].sort());
  });

  it('RegionDrain (types_ingest.ts) has exactly the served IngestRegionDrainResponse properties', () => {
    const DRAIN_KEYS = [
      'pending_detection',
      'pending_verification',
      'total_unfinished',
      'drained',
      'stable_for_s',
      'observed_at',
      'region_dependencies',
      'stall_reason',
    ] satisfies (keyof RegionDrain)[];
    expect([...DRAIN_KEYS].sort()).toEqual(keysOf('IngestRegionDrainResponse'));
  });

  it('the direct upload sign and finish types have exactly the served properties', () => {
    const exact = <T extends object>(keys: (keyof T)[], schema: string): void =>
      expect([...keys].sort()).toEqual(keysOf(schema));
    exact<DirectUploadSignFile>(
      ['name', 'size', 'content_type'],
      'DirectUploadFileRequest',
    );
    exact<DirectUploadSignRequest>(['files'], 'DirectUploadSignRequest');
    exact<DirectUploadPostFile>(['index', 'key', 'post'], 'DirectUploadPostFile');
    exact<DirectUploadPostFile['post']>(['url', 'fields'], 'DirectUploadPost');
    exact<DirectUploadMultipartFile>(
      ['index', 'key', 'multipart_id', 'part_size', 'parts'],
      'DirectUploadMultipartFile',
    );
    exact<DirectUploadMultipartFile['parts'][number]>(
      ['number', 'url'],
      'DirectUploadPart',
    );
    exact<DirectUploadSignResponse>(
      ['upload_id', 'expires_at', 'files'],
      'DirectUploadSignResponse',
    );
    exact<DirectUploadFinishFile>(
      ['index', 'name', 'identifier', 'multipart_id', 'parts'],
      'DirectUploadFinishFile',
    );
    exact<NonNullable<DirectUploadFinishFile['parts']>[number]>(
      ['number', 'etag'],
      'DirectUploadFinishPart',
    );
    exact<DirectUploadFinishRequest>(['files', 'source'], 'DirectUploadFinishRequest');
    exact<DirectUploadRejected>(['index', 'name', 'error'], 'DirectUploadRejected');
    exact<DirectUploadFinishResponse>(
      ['ingest', 'rejected'],
      'DirectUploadFinishResponse',
    );
  });

  it('the finish rejection codes equal the served enum', () => {
    const served = (
      schemas['DirectUploadRejected'] as unknown as {
        properties: { error: { enum: string[] } };
      }
    ).properties.error.enum;
    const client: DirectUploadRejected['error'][] = [
      'not_found',
      'too_large',
      'bad_type',
      'bad_parts',
      'failed',
    ];
    expect([...served].sort()).toEqual([...client].sort());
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
