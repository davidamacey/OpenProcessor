/**
 * A body over `client_max_body_size` is refused by nginx itself. Without an `error_page` that is
 * nginx's HTML page; the config sends it to a named location that returns the API's own 413 body
 * as JSON, naming the cap of the location that refused. The conf is read as text and the
 * placeholders are substituted as docker-entrypoint.sh does, so no container is needed.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const rawConf = readFileSync(path.resolve(process.cwd(), 'nginx.conf'), 'utf-8');

function rendered(ingestMb: string, datasetMb: string): string {
  return rawConf
    .replaceAll('__INGEST_MAX_REQUEST_MB__', ingestMb)
    .replaceAll('__DATASET_UPLOAD_MAX_MB__', datasetMb);
}

/** The body of a named location, up to the closing brace at the start of a line. */
function named(conf: string, name: string): string {
  const m = conf.match(new RegExp(`location @${name} \\{\\n([\\s\\S]*?)\\n    \\}`));
  expect(m, `nginx.conf has no location @${name}`).not.toBeNull();
  return m![1]!;
}

/** The JSON a named location returns for a 413, with `$request_id` filled in. */
function served(conf: string, name: string): Record<string, unknown> {
  const body = named(conf, name);
  expect(body).toContain('default_type application/json;');
  const ret = body.match(/return 413 '(.*)';/);
  expect(ret, `@${name} returns no 413 body`).not.toBeNull();
  return JSON.parse(ret![1]!.replaceAll('$request_id', 'req-1')) as Record<
    string,
    unknown
  >;
}

describe('nginx.conf body-size refusal', () => {
  it('answers the ingest and general API caps with the API 413 body as JSON', () => {
    const body = served(rendered('256', '2048'), 'request_too_large');
    expect(body).toEqual({
      detail: 'File too large. Maximum: 256MB',
      max_file_size_mb: 256,
      code: 'proxy_body_too_large',
      request_id: 'req-1',
    });
  });

  it('answers the dataset upload cap with its own number', () => {
    const body = served(rendered('256', '2048'), 'dataset_too_large');
    expect(body.detail).toBe('File too large. Maximum: 2048MB');
    expect(body.max_file_size_mb).toBe(2048);
  });

  it('follows a raised cap, so the sentence is the cap the location enforces', () => {
    expect(served(rendered('512', '4096'), 'request_too_large').detail).toBe(
      'File too large. Maximum: 512MB',
    );
  });

  it('sends every location that sets a body cap to the refusal that names that cap', () => {
    const blocks = [
      ...rawConf.matchAll(/^ {4}location ([^{\n]+) \{\n([\s\S]*?)\n {4}\}/gm),
    ].filter((m) => m[2]!.includes('client_max_body_size __'));
    // ingest, export builds, dataset upload, the general API location and the share upload; the 4k limit of the
    // three small visitor routes is a literal and is checked in nginxShare.test.ts
    expect(blocks.length).toBe(5);
    for (const [, loc, body] of blocks) {
      const cap = body!.match(/client_max_body_size (__[A-Z_]+__)m;/)![1]!;
      const page = body!.match(/error_page 413 @(\w+);/);
      expect(page, `${loc} has no error_page 413`).not.toBeNull();
      expect(named(rawConf, page![1]!), `${loc} names another cap`).toContain(`${cap}MB`);
    }
  });

  it('refuses a detector upload over the core API cap with the cap the API itself names', () => {
    // src/routers/models_export.py MAX_FILE_SIZE_MB = 500 (tests/test_nginx_not_served_namespaces.py
    // holds the two numbers together); the location allows 512m so the API's own 413 comes first
    const body = served(rendered('256', '2048'), 'model_too_large');
    expect(body.detail).toBe('File too large. Maximum: 500MB');
    expect(body.max_file_size_mb).toBe(500);
    expect(body.code).toBe('proxy_body_too_large');
  });

  it('serves the refusal with the security headers and the request id', () => {
    for (const name of ['request_too_large', 'dataset_too_large', 'model_too_large']) {
      const body = named(rawConf, name);
      expect(body).toContain('include /etc/nginx/snippets/security-headers.conf;');
      expect(body).toContain('add_header X-Request-ID $request_id always;');
    }
  });
});
