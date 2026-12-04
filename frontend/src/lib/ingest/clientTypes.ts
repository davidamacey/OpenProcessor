/**
 * What the ingest screens need beside the generated wire interfaces (`$contracts/ts/curationWire`):
 * the browser-side upload request (it holds `File`s) and the path lookup answer, which no response
 * model describes.
 */
export interface IngestPathLookupResponse {
  known_paths: Record<string, string>;
}

export interface IngestUploadRequest {
  files: File[];
  identifiers: string[];
  source: string;
}
