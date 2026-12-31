/**
 * The two builds of a training set answer only when the whole dataset is written, so nginx must wait
 * longer for them than for the rest of the API. Read from the conf as the entrypoint renders it,
 * picking the location as nginx does (the first matching regex in file order).
 * https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_read_timeout
 */
import { describe, expect, it } from 'vitest';

import { render } from '$lib/test/nginxRender';

/** The body of the first `location ~` whose pattern matches `requestPath`. */
function locationOf(conf: string, requestPath: string): string {
  const found = [
    ...conf.matchAll(/^ {4}location ~ ([^\n]+) \{\n([\s\S]*?)\n {4}\}/gm),
  ].find((m) => new RegExp(m[1]!.trim()).test(requestPath));
  expect(found, `no location takes ${requestPath}`).toBeDefined();
  return found![2]!;
}

const readTimeout = (body: string) => body.match(/proxy_read_timeout (\d+)s;/)?.[1];

describe('nginx.conf read timeout of an export build', () => {
  const conf = render({}).conf;

  it.each(['yolo', 'single_class'])('waits ten minutes for /export/%s', (kind) => {
    const body = locationOf(conf, `/curation/projects/p1/export/${kind}`);
    expect(readTimeout(body)).toBe('600');
    expect(body).toContain('proxy_pass $api_upstream;');
    // as the general API location these two routes had before
    expect(body).toContain('client_max_body_size 256m;');
    expect(body).toContain('error_page 413 @request_too_large;');
    expect(body).toContain('proxy_set_header X-Accel-Support "";');
  });

  it.each(['yolo/preview', 'status', 'datasets', 'single_class/status'])(
    'keeps the general limit for /export/%s',
    (route) => {
      expect(readTimeout(locationOf(conf, `/curation/projects/p1/export/${route}`))).toBe(
        '120',
      );
    },
  );
});
