/**
 * Share pages and share answers leave Cropwright's nginx with headers that keep them out of search
 * engines, referrers and caches, and with the visitor's own address (never one the visitor wrote).
 * The conf is read as text, as `nginxBodyLimit.test.ts` does; a selector is run as the regular
 * expression nginx would use, with the API prefix substituted as docker-entrypoint.sh does.
 *
 * nginx docs: ngx_http_core_module `location` (an exact match wins, then the longest `^~` prefix,
 * then the first matching regular expression in file order), ngx_http_headers_module (`add_header`
 * is inherited only by a location that sets none of its own), ngx_http_proxy_module
 * (`$proxy_add_x_forwarded_for` appends what the visitor wrote).
 * https://nginx.org/en/docs/http/ngx_http_core_module.html#location
 * https://nginx.org/en/docs/http/ngx_http_headers_module.html#add_header
 * https://nginx.org/en/docs/http/ngx_http_proxy_module.html#var_proxy_add_x_forwarded_for
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const frontend = (name: string) =>
  readFileSync(path.resolve(process.cwd(), name), 'utf-8');
const conf = frontend('nginx.conf');
const API = '/curation';

interface Loc {
  selector: string;
  body: string;
  index: number;
}

const locations: Loc[] = [
  ...conf.matchAll(/^ {4}location ([^{\n]+) \{\n([\s\S]*?)\n {4}\}/gm),
].map((m) => ({ selector: m[1]!, body: m[2]!, index: m.index! }));

const SECURITY = 'include /etc/nginx/snippets/security-headers.conf;';
const NO_REFERRER = 'set $op_referrer_policy "no-referrer";';
const NO_INDEX = 'add_header X-Robots-Tag "noindex, nofollow, noarchive" always;';

const isPage = (l: Loc) => l.selector === '= /s' || l.selector === '^~ /s/';
const isShareApi = (l: Loc) =>
  /^~ \^__API_PREFIX__\/(s\/|\(s\/|\(s\|shared\))/.test(l.selector);
const shareLocations = locations.filter((l) => isPage(l) || isShareApi(l));

/** The first location nginx would pick for `uri`, by the rules of the `location` directive. */
function pick(uri: string): Loc | undefined {
  const exact = locations.find((l) => l.selector === `= ${uri}`);
  if (exact) return exact;
  const prefixes = locations
    .filter((l) => l.selector.startsWith('^~ ') && uri.startsWith(l.selector.slice(3)))
    .sort((a, b) => b.selector.length - a.selector.length);
  if (prefixes[0]) return prefixes[0];
  const regex = locations.find(
    (l) =>
      l.selector.startsWith('~ ') &&
      new RegExp(l.selector.slice(2).replaceAll('__API_PREFIX__', API)).test(uri),
  );
  if (regex) return regex;
  return locations
    .filter((l) => !/^(=|\^~|~\*?|@)\s/.test(l.selector) && uri.startsWith(l.selector))
    .sort((a, b) => b.selector.length - a.selector.length)[0];
}

describe('the share page locations', () => {
  it('are the exact /s and the prefix /s/, never the bare prefix /s', () => {
    expect(locations.filter(isPage).map((l) => l.selector)).toEqual(['= /s', '^~ /s/']);
    for (const l of locations) {
      expect(l.selector, 'a bare /s prefix also matches /settings and /shared').not.toBe(
        '/s',
      );
      expect(l.selector).not.toBe('^~ /s');
    }
  });

  it('serve the app shell for a share page and nothing else of the site', () => {
    expect(pick('/s')?.selector).toBe('= /s');
    expect(pick('/s/abc')?.selector).toBe('^~ /s/');
    expect(pick('/s/abc/photos/def')?.selector).toBe('^~ /s/');
    for (const page of [
      '/settings',
      '/library',
      '/shared',
      '/shared/albums/x',
      '/sync',
    ]) {
      expect(pick(page)?.selector, page).toBe('/');
    }
    for (const l of locations.filter(isPage))
      expect(l.body).toContain('try_files /index.html =404;');
  });

  it('are never cached, as the app shell is not', () => {
    for (const l of locations.filter(isPage)) {
      expect(l.body).toContain(
        'add_header Cache-Control "no-cache, no-store, must-revalidate" always;',
      );
    }
  });
});

describe('every share location', () => {
  it('is found: two pages and three API locations', () => {
    expect(shareLocations.length).toBe(5);
  });

  it('includes the security headers, keeps the page out of referrers and search engines', () => {
    for (const l of shareLocations) {
      expect(l.body, l.selector).toContain(SECURITY);
      expect(l.body, l.selector).toContain(NO_REFERRER);
      expect(l.body, l.selector).toContain(NO_INDEX);
    }
  });

  it('send one Referrer-Policy: the snippet adds it, the location only chooses its value', () => {
    // two add_header lines of one name are two header fields, which a browser reads as a
    // comma-joined list (P15-11); a location sets the variable the snippet's single line uses
    const snippet = frontend('nginx-security-headers.conf');
    const adds = (text: string) => [
      ...text.matchAll(/^\s*add_header Referrer-Policy /gm),
    ];
    expect(adds(snippet)).toHaveLength(1);
    expect(snippet).toContain('add_header Referrer-Policy $op_referrer_policy always;');
    expect(conf).toMatch(
      /^ {4}set \$op_referrer_policy "strict-origin-when-cross-origin";$/m,
    );
    for (const l of shareLocations) {
      expect(adds(l.body), l.selector).toHaveLength(0);
      expect(l.body.match(/set \$op_referrer_policy /g), l.selector).toHaveLength(1);
    }
    // the variable is defined before the first include of the snippet at the server level
    expect(conf.indexOf('set $op_referrer_policy')).toBeLessThan(conf.indexOf(SECURITY));
  });

  it('adds no Cache-Control to an API answer: the API says no-store for JSON and private for pictures', () => {
    for (const l of shareLocations.filter(isShareApi)) {
      expect(l.body, l.selector).not.toMatch(/add_header Cache-Control|expires /);
      expect(l.body, l.selector).not.toContain('proxy_hide_header Cache-Control');
    }
  });

  it('shows its own static CSP, never the edge CSP that names the map tile server (P15-15), on the pages that serve the shell', () => {
    for (const l of locations.filter(isPage)) {
      expect(l.body, l.selector).toContain('include /etc/nginx/snippets/csp-share.conf;');
      expect(l.body, l.selector).not.toContain('edge.d/csp.conf');
    }
  });
});

describe('the share API locations', () => {
  const api = shareLocations.filter(isShareApi);

  it('pass the connection address, replacing what the visitor wrote', () => {
    for (const l of api) {
      expect(l.body, l.selector).toContain(
        'proxy_set_header X-Forwarded-For $remote_addr;',
      );
      expect(l.body, l.selector).not.toContain('$proxy_add_x_forwarded_for');
      expect(l.body, l.selector).toContain('proxy_set_header X-Accel-Support "";');
    }
  });

  it('are declared before the general API location, which would otherwise answer first', () => {
    const general = locations.find((l) => l.selector === '~ ^__API_PREFIX__/')!;
    expect(general).toBeDefined();
    for (const l of api) expect(l.index, l.selector).toBeLessThan(general.index);
  });

  it('answer the visitor routes, the recipient routes and the share zip file', () => {
    const routes = [
      `${API}/s/0a1b/photos`,
      `${API}/s/0a1b/photos/c2d3/thumbnail`,
      `${API}/s/0a1b/zip`,
      `${API}/s/0a1b/zip/e4f5`,
      `${API}/s/0a1b/zip/e4f5/file`,
      `${API}/shared`,
      `${API}/shared/partners`,
      `${API}/shared/albums/0a1b/photos/c2d3/download`,
    ];
    for (const route of routes) {
      const loc = pick(route);
      expect(loc && isShareApi(loc), route).toBe(true);
      expect(loc!.body, route).toContain(NO_REFERRER);
      expect(loc!.body, route).toContain(NO_INDEX);
    }
  });

  it('leave the other routes to the locations they had', () => {
    for (const route of [
      `${API}/server/remote_access`,
      `${API}/sessions`,
      `${API}/shares`,
      `${API}/projects/p/library/shares/links`,
      `${API}/account/groups`,
    ]) {
      const loc = pick(route);
      expect(loc && isShareApi(loc), route).toBe(false);
    }
  });

  it('give the three small visitor POST routes a body limit of 4k, and no other route', () => {
    const small = api.filter((l) => l.body.includes('client_max_body_size 4k;'));
    expect(small.length).toBe(1);
    for (const route of [`${API}/s/open`, `${API}/s/0a1b/password`, `${API}/s/0a1b/me`]) {
      expect(pick(route), route).toBe(small[0]);
    }
    for (const route of [
      `${API}/s/0a1b`,
      `${API}/s/0a1b/photos`,
      `${API}/s/0a1b/upload`,
      `${API}/s/0a1b/zip`,
      `${API}/shared/albums/0a1b/photos`,
    ]) {
      expect(pick(route), route).not.toBe(small[0]);
    }
  });

  it('keep the upload size and timeout of an upload for the two guest and member upload routes', () => {
    for (const route of [`${API}/s/0a1b/upload`, `${API}/shared/albums/0a1b/upload`]) {
      const loc = pick(route)!;
      expect(isShareApi(loc), route).toBe(true);
      expect(loc.body, route).toContain(
        'client_max_body_size __INGEST_MAX_REQUEST_MB__m;',
      );
      expect(loc.body, route).toContain('error_page 413 @request_too_large;');
      expect(loc.body, route).toContain('proxy_request_buffering off;');
      expect(loc.body, route).toContain('proxy_read_timeout 600s;');
    }
  });

  it('leave every other share route at nginx’s own 1 MB body limit', () => {
    const loc = pick(`${API}/s/0a1b/photos`)!;
    expect(loc.body).not.toContain('client_max_body_size');
  });
});

describe('robots.txt', () => {
  it('keeps crawlers off the share pages and the API', () => {
    const lines = frontend('static/robots.txt')
      .split('\n')
      .map((l) => l.trim());
    expect(lines).toContain('User-agent: *');
    expect(lines).toContain('Disallow: /s/');
    expect(lines).toContain('Disallow: __API_PREFIX__/');
  });

  it('has its API prefix substituted at container start, like the bundle', () => {
    expect(frontend('docker-entrypoint.sh')).toMatch(/-name 'robots\.txt'/);
  });
});
