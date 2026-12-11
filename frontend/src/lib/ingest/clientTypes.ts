/**
 * What the ingest screens need beside the generated wire interfaces (`$contracts/ts/curationWire`):
 * the browser-side upload request (it holds `File`s) and the path lookup answer, which no response
 * model describes.
 */
export interface IngestPathLookupResponse {
  known_paths: Record<string, string>;
}

import type { WithSkippedStages } from '$lib/processing/skipStages';

export interface IngestUploadRequest extends WithSkippedStages {
  files: File[];
  identifiers: string[];
  source: string;
}
