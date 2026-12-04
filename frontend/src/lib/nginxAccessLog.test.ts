/**
 * The Google sign-in sends the browser back to `/?code=...&state=...` on Cropwright's root page. The
 * nginx access log must not record that code, neither in the request line nor in the Referer of the
 * assets the page then loads. The access log format is read from `nginx.conf` and the two `map` blocks
 * that clean the request line and the referrer are run here on sample addresses (nginx maps match the
 * first regular expression in file order, else the default).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

// The entrypoint fills in the API prefix at container start; the maps are run with the default one.
const conf = readFileSync(path.resolve(process.cwd(), 'nginx.conf'), 'utf-8').replaceAll(
  '__API_PREFIX__',
  '/curation',
);

/**
 * Run the `map $source $target { ... }` block of `nginx.conf` on `value`. A result is a variable
 * (`$name`, here a named group of the pattern) or a quoted string that interpolates `${name}`
 * (https://nginx.org/en/docs/http/ngx_http_map_module.html).
 */
function mapped(source: string, target: string, value: string): string {
  const block = conf.match(
    new RegExp(`map \\$${source} \\$${target} \\{\\n([\\s\\S]*?)\\n\\}`),
  );
  expect(block, `no map ${source} ${target}`).not.toBeNull();
  let fallback = '';
  for (const line of block![1]!.split('\n').map((l) => l.trim().replace(/;$/, ''))) {
    if (!line || line.startsWith('#')) continue;
    const [pattern, result] = line.split(/\s+(?=\S+$)/) as [string, string];
    if (pattern === 'default') {
      fallback = result;
      continue;
    }
    expect(pattern.startsWith('~')).toBe(true);
    const found = value.match(new RegExp(pattern.slice(1)));
    if (found) {
      const group = (name: string) => found.groups?.[name] ?? '';
      if (result.startsWith('"')) {
        return result
          .slice(1, -1)
          .replace(/\$\{(\w+)\}/g, (_, name: string) => group(name));
      }
      return group(result.slice(1));
    }
  }
  return fallback === '$' + source ? value : fallback;
}

const request = (uri: string) => mapped('request_uri', 'logged_request_uri', uri);
const referer = (uri: string) => mapped('http_referer', 'logged_referer', uri);

describe('the access log of the Google sign-in redirect', () => {
  it('logs the request path without the query when the query holds a code', () => {
    expect(request('/?code=4%2F0AUTH&state=memories.abc&scope=x')).toBe('/');
    expect(request('/?state=memories.abc&code=4%2F0AUTH')).toBe('/');
    expect(request('/?scope=x&state=s&code=1&authuser=0')).toBe('/');
  });

  it('keeps every other query, a cancelled sign-in and a field that only ends in code', () => {
    expect(request('/?error=access_denied&state=memories.abc')).toBe(
      '/?error=access_denied&state=memories.abc',
    );
    expect(request('/curation/projects/p/library/search?q=code=1')).toBe(
      '/curation/projects/p/library/search?q=code=1',
    );
    expect(request('/x?zipcode=12345&a=1')).toBe('/x?zipcode=12345&a=1');
    expect(request('/index.html')).toBe('/index.html');
  });

  it('hides the token of a setup link in the logged path and keeps the rest', () => {
    expect(request('/curation/auth/setup/SECRET-token_1')).toBe(
      '/curation/auth/setup/***',
    );
    expect(request('/curation/auth/setup/SECRET?x=1')).toBe(
      '/curation/auth/setup/***?x=1',
    );
    expect(request('/curation/auth/status')).toBe('/curation/auth/status');
  });

  it('hides the token of the setup page and of an unsubscribe link too', () => {
    expect(request('/setup/SECRET-token_1')).toBe('/setup/***');
    expect(request('/curation/notifications/unsubscribe/SECRET')).toBe(
      '/curation/notifications/unsubscribe/***',
    );
    expect(request('/setup')).toBe('/setup');
  });

  it('hides the token in the referrer of the assets the setup page loads', () => {
    expect(referer('https://photos.example.test:5184/setup/SECRET-token_1')).toBe(
      'https://photos.example.test:5184/setup/***',
    );
    expect(referer('http://127.0.0.1:5184/setup/SECRET?x=1')).toBe(
      'http://127.0.0.1:5184/setup/***',
    );
  });

  it('never logs the query of a referrer (the assets of the callback page carry its address)', () => {
    expect(referer('http://127.0.0.1:5184/?code=4%2F0AUTH&state=s')).toBe(
      'http://127.0.0.1:5184/',
    );
    expect(referer('http://127.0.0.1:5184/library/calendars')).toBe(
      'http://127.0.0.1:5184/library/calendars',
    );
    expect(referer('')).toBe('');
  });

  it('writes the server log in a format that uses only the cleaned variables', () => {
    const format = conf.match(/log_format cropwright([^;]*);/);
    expect(format).not.toBeNull();
    const text = format![1]!;
    expect(text).toContain('$logged_request_uri');
    expect(text).toContain('$logged_referer');
    for (const raw of [
      '$request ',
      '$request"',
      '$request_uri',
      '$args',
      '$query_string',
      '$http_referer',
    ]) {
      expect(text, `the format uses ${raw}`).not.toContain(raw);
    }
    expect(conf).toMatch(
      /server \{[\s\S]*?access_log \/var\/log\/nginx\/access\.log cropwright;/,
    );
  });
});
