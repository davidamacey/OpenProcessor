/**
 * Video bytes are served by nginx from read-only mounts (X-Accel-Redirect): the API checks the
 * request and names the file, nginx sends it. The conf and its snippet are read as text, so no
 * container is needed. The pieces that must agree: the video location sets the header the API
 * trusts, no other API location lets a client's own value through, the two internal locations are
 * `internal` aliases of the mounts, and a file nginx cannot open falls back to the API stream.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const conf = readFileSync(path.resolve(process.cwd(), 'nginx.conf'), 'utf-8');
const snippet = readFileSync(
  path.resolve(process.cwd(), 'nginx-accel-file.conf'),
  'utf-8',
);
const dockerfile = readFileSync(path.resolve(process.cwd(), 'Dockerfile'), 'utf-8');

/** Every four-space-indented location block of the server: its header line and its body. */
function locations(): { head: string; body: string }[] {
  return [...conf.matchAll(/^ {4}location ([^{\n]+) \{\n([\s\S]*?)\n {4}\}/gm)].map(
    (m) => ({
      head: m[1]!,
      body: m[2]!,
    }),
  );
}

function location(head: string): string {
  const found = locations().find((l) => l.head === head);
  expect(found, `nginx.conf has no location ${head}`).toBeDefined();
  return found!.body;
}

/** Directive lines of a block, comments dropped. */
function directives(body: string): string[] {
  return body
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l !== '' && !l.startsWith('#'));
}

const VIDEO =
  '~ ^__API_PREFIX__/projects/[^/]+/library/videos/[^/]+/(file|remux|hls/[^/]+)$';

describe('nginx.conf X-Accel-Redirect', () => {
  it('the video location tells the API it can serve an internal path', () => {
    const lines = directives(location(VIDEO));
    expect(lines).toContain('proxy_set_header X-Accel-Support x-accel-redirect;');
    expect(lines).toContain('proxy_buffering off;');
  });

  it('every other API location clears a header the client sent', () => {
    const api = locations().filter(
      (l) =>
        l.head.includes('__API_PREFIX__') &&
        l.head !== VIDEO &&
        l.body.includes('proxy_pass'),
    );
    // the ingest, label operations, dataset upload and general locations, and the three share ones
    expect(api.length).toBe(7);
    for (const { head, body } of api) {
      expect(directives(body), head).toContain('proxy_set_header X-Accel-Support "";');
    }
  });

  it('the token is set in exactly one place', () => {
    expect(
      conf.match(/proxy_set_header X-Accel-Support x-accel-redirect;/g),
    ).toHaveLength(1);
  });

  it('serves the store and the source folder only from internal aliases of the mounts', () => {
    const wanted: Record<string, string> = {
      '^~ /_op_store/': '/data/store/',
      '^~ /_op_source/': '/data/source/',
    };
    for (const [head, mount] of Object.entries(wanted)) {
      const lines = directives(location(head));
      expect(lines[0], head).toBe('internal;');
      expect(lines, head).toContain(`alias ${mount};`);
      expect(lines, head).toContain('include /etc/nginx/snippets/accel-file.conf;');
      expect(
        lines.some((l) => l.startsWith('proxy_pass')),
        head,
      ).toBe(false);
    }
  });

  it('no other location can reach the mounts', () => {
    const aliases = locations().filter((l) => /^\s*alias /m.test(l.body));
    expect(aliases.map((l) => l.head).sort()).toEqual([
      '= /trust/ca.pem',
      '^~ /_op_source/',
      '^~ /_op_store/',
    ]);
    for (const { head, body } of aliases.filter((l) => l.head !== '= /trust/ca.pem')) {
      expect(directives(body)[0], head).toBe('internal;');
    }
  });

  it('the one public alias is the authority certificate: an exact match on one file, never a folder or a mount', () => {
    const lines = directives(location('= /trust/ca.pem'));
    expect(lines).toContain('alias /run/secrets/op_tls/ca.pem;');
    const aliasTargets = lines.filter((l) => l.startsWith('alias '));
    expect(aliasTargets).toHaveLength(1);
    expect(aliasTargets[0]).not.toMatch(/\/data\/|\/;$/);
    expect(lines).not.toContain('internal;');
    expect(lines).toContain('add_header Cache-Control "no-store";');
  });

  it('falls back to the API stream, asked without the header, when a file cannot be opened', () => {
    expect(directives(snippet)).toContain('error_page 403 404 = @op_video_stream;');
    const lines = directives(
      conf.match(/location @op_video_stream \{\n([\s\S]*?)\n {4}\}/)?.[1] ?? '',
    );
    expect(lines).toContain('proxy_pass $api_upstream$request_uri;');
    expect(lines).toContain('proxy_set_header X-Accel-Support "";');
    expect(lines).toContain('proxy_buffering off;');
  });
});

describe('nginx-accel-file.conf', () => {
  const lines = directives(snippet);

  it('sends with sendfile and tcp_nopush, in bounded chunks, one range at most', () => {
    expect(lines).toEqual(
      expect.arrayContaining([
        'sendfile on;',
        'tcp_nopush on;',
        'sendfile_max_chunk 1m;',
        'max_ranges 1;',
      ]),
    );
  });

  it('leaves direct I/O and AIO off, so a seek into a hot file is served from the page cache', () => {
    expect(lines.some((l) => /^(aio|directio)\b/.test(l))).toBe(false);
  });

  it('keeps the security headers and the request id on the answer', () => {
    expect(lines).toContain('include /etc/nginx/snippets/security-headers.conf;');
    expect(lines).toContain('add_header X-Request-ID $request_id always;');
  });

  it('is copied into the image where the conf includes it', () => {
    expect(dockerfile).toContain(
      'COPY nginx-accel-file.conf /etc/nginx/snippets/accel-file.conf',
    );
  });
});
