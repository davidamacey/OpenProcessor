/**
 * The edge of Cropwright's nginx: HTTPS, HSTS, the content security policy, the client address and
 * the gateway's admin check. Runs the real docker-entrypoint.sh against the real nginx files
 * (src/lib/test/nginxRender.ts), so no container is needed.
 *
 * nginx docs: ngx_http_ssl_module, ngx_http_realip_module, ngx_http_headers_module (add_header is
 * inherited only by a location that sets none of its own), ngx_http_auth_request_module.
 */
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';

import {
  gatewayConf,
  headersConf,
  locations,
  nginxConf,
  notServedPatterns,
  regexLocationAnswer,
  render,
  shareCspConf,
  tlsConf,
} from '$lib/test/nginxRender';

const frontend = (name: string) =>
  readFileSync(path.resolve(process.cwd(), name), 'utf-8');
const TLS = { certificate: 'both' } as const;
const listens = (text: string) =>
  [...text.matchAll(/^\s*listen\s+[^;]+;/gm)].map((m) => m[0].trim());

describe('the render helper', () => {
  it('leaves no temp folder, also with a certificate folder nobody may read', () => {
    const temp = mkdtempSync(path.join(tmpdir(), 'edge-test-'));
    vi.stubEnv('TMPDIR', temp);
    try {
      render({}, { ...TLS, tlsMode: 0o000 });
      expect(readdirSync(temp)).toEqual([]);
    } finally {
      vi.unstubAllEnvs();
      rmSync(temp, { recursive: true });
    }
  });
});

describe('the listener', () => {
  it('is plain http on 8080 without a certificate, with no TLS directive anywhere', () => {
    const r = render({});
    expect(r.status).toBe(0);
    expect(listens(r.edge.listen!)).toEqual(['listen 8080;']);
    for (const text of [
      r.conf,
      r.edge.listen!,
      r.edge['real-ip']!,
      r.edge.hsts!,
      r.edge.csp!,
    ])
      expect(text).not.toMatch(/\bssl_|\blisten[^;]*\bssl\b|error_page 497/);
  });

  it('is a TLS listener only, with Mozilla intermediate settings, when both files are mounted', () => {
    const r = render({}, TLS);
    expect(r.status).toBe(0);
    expect(listens(r.edge.listen!)).toEqual(['listen 8080 ssl;']);
    const conf = r.edge.listen!;
    expect(conf).toContain('ssl_certificate     /run/secrets/op_tls/fullchain.pem;');
    expect(conf).toContain('ssl_certificate_key /run/secrets/op_tls/privkey.pem;');
    expect(conf).toContain('ssl_protocols TLSv1.2 TLSv1.3;');
    expect(conf).toContain('ssl_session_tickets off;');
    expect(conf).not.toMatch(/\bTLSv1(\.0|\.1)?\s*;|SSLv/);
    expect(conf).not.toMatch(/\b(RC4|3DES|CBC|MD5|NULL|aNULL|eNULL)\b/);
  });

  it('refuses to start when it cannot read the certificate folder, instead of serving plain http', () => {
    const r = render({}, { ...TLS, tlsMode: 0o000 });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('is not readable by uid');
    expect(r.edge.listen).toBeNull();
  });

  it('turns a plain request to the TLS port into a redirect to the same host and port', () => {
    expect(tlsConf).toContain('error_page 497 =301 https://$http_host$request_uri;');
    // nginx listens on 8080 in the container: $server_port would name a port the browser cannot reach
    expect(tlsConf).not.toContain('$server_port');
  });

  it('keeps every TLS directive in the TLS snippet, and the main file free of a listen of its own', () => {
    expect(listens(nginxConf)).toEqual([]);
    expect(nginxConf).toContain('include /etc/nginx/edge.d/listen.conf;');
    expect(nginxConf).not.toMatch(/\bssl_|error_page 497/);
    expect(gatewayConf).not.toMatch(/\bssl_|error_page 497/);
  });

  for (const half of ['cert-only', 'key-only'] as const) {
    it(`refuses to start with only ${half === 'cert-only' ? 'the certificate' : 'the key'} mounted`, () => {
      const r = render({}, { certificate: half });
      expect(r.status).not.toBe(0);
      expect(r.stderr).toContain('fullchain.pem and privkey.pem');
    });
  }
});

describe('HSTS', () => {
  it('is absent without TLS, and with TLS unless OP_TLS_HSTS is on', () => {
    expect(render({}).edge.hsts).toBe('');
    expect(render({}, TLS).edge.hsts).toBe('');
    expect(render({ OP_TLS_HSTS: 'false' }, TLS).edge.hsts).toBe('');
  });

  it('is max-age one year, with no includeSubDomains and no preload, when on with a certificate', () => {
    const hsts = render({ OP_TLS_HSTS: 'true' }, TLS).edge.hsts!;
    expect(hsts).toContain(
      'add_header Strict-Transport-Security "max-age=31536000" always;',
    );
    expect(hsts).not.toMatch(/includeSubDomains|preload/i);
  });

  it('refuses to start when on without a certificate, and on an unreadable value', () => {
    const noCert = render({ OP_TLS_HSTS: 'true' });
    expect(noCert.status).not.toBe(0);
    expect(noCert.stderr).toContain('OP_TLS_HSTS');
    const bad = render({ OP_TLS_HSTS: 'maybe' }, TLS);
    expect(bad.status).not.toBe(0);
    expect(bad.stderr).toContain('OP_TLS_HSTS');
  });

  it('reaches every response through the shared header snippet', () => {
    expect(headersConf).toContain('include /etc/nginx/edge.d/hsts.conf;');
  });
});

describe("the install's own certificate authority", () => {
  // The installer copies the PUBLIC certificate of its local authority next to the served pair
  // (secrets/tls/ca.pem); a phone downloads it here and trusts it once. Nothing else of the folder is
  // reachable: the location names one file, never a directory.
  const trust = () => locations(nginxConf).get('= /trust/ca.pem')!;

  it('serves one file, the public certificate, as a certificate download', () => {
    expect(trust()).toContain('alias /run/secrets/op_tls/ca.pem;');
    expect(trust()).toContain('default_type application/x-x509-ca-cert;');
    expect(trust()).toContain('Content-Disposition');
    expect(trust()).toContain('include /etc/nginx/snippets/security-headers.conf;');
  });

  it('never names the key, and never serves a folder of the secrets', () => {
    for (const [name, body] of locations(nginxConf)) {
      if (!body.includes('/run/secrets')) continue;
      expect(name).toBe('= /trust/ca.pem');
      expect(body).not.toContain('privkey');
    }
  });
});

describe('headers inheritance', () => {
  // add_header is inherited only into a location that has none of its own, so every location that
  // sets one must include the shared snippet (or, for the docs, restate the set).
  it('every location that sets a header includes the shared snippet or is the docs location', () => {
    for (const [name, body] of locations(nginxConf)) {
      if (!body.includes('add_header')) continue;
      if (name === '^~ /OpenProcessor/') continue;
      expect(body, name).toContain('include /etc/nginx/snippets/security-headers.conf;');
    }
  });

  it('the docs location restates the set, frames only itself and carries HSTS', () => {
    const docs = locations(nginxConf).get('^~ /OpenProcessor/')!;
    expect(docs).toContain("add_header Content-Security-Policy \"frame-ancestors 'self'");
    expect(docs).toContain('include /etc/nginx/edge.d/hsts.conf;');
  });

  it('the server-level include and the location-level ones come from one snippet', () => {
    expect(nginxConf).toContain('include /etc/nginx/snippets/security-headers.conf;');
  });
});

describe('content security policy', () => {
  const policy = (env: Record<string, string>) =>
    render(env).edge.csp!.match(/Content-Security-Policy "([^"]+)"/)![1]!;
  const directive = (text: string, name: string) =>
    text
      .split(';')
      .map((d) => d.trim())
      .find((d) => d.startsWith(`${name} `));

  it('sends the frame, object, base and form directives with every response', () => {
    for (const d of [
      "frame-ancestors 'none'",
      "object-src 'none'",
      "base-uri 'self'",
      "form-action 'self'",
    ])
      expect(headersConf).toContain(d);
  });

  it("has the app's fetch directives, never unsafe-eval, never a script or default source", () => {
    const csp = policy({});
    expect(directive(csp, 'style-src')).toBe("style-src 'self' 'unsafe-inline'");
    expect(directive(csp, 'worker-src')).toBe("worker-src 'self' blob:");
    expect(directive(csp, 'child-src')).toBe('child-src blob:');
    expect(directive(csp, 'font-src')).toBe("font-src 'self' data:");
    expect(csp).not.toMatch(/unsafe-eval/);
    // the script policy is the one SvelteKit hashes into the page; a default-src here would govern it
    expect(csp).not.toMatch(/script-src|default-src/);
  });

  it('names the tile server of the default map and of OP_MAP_TILE_URL, and only that origin', () => {
    const osm = policy({});
    expect(directive(osm, 'img-src')).toBe(
      "img-src 'self' data: blob: https://tile.openstreetmap.org",
    );
    expect(directive(osm, 'connect-src')).toBe(
      "connect-src 'self' https://tile.openstreetmap.org",
    );
    const own = policy({
      OP_MAP_TILE_URL: 'https://tiles.example.org:8443/{z}/{x}/{y}.png',
    });
    expect(directive(own, 'img-src')).toContain('https://tiles.example.org:8443');
    expect(own).not.toContain('openstreetmap');
  });

  it('adds no origin when the tiles come from this server', () => {
    const csp = policy({ OP_MAP_TILE_URL: '/t/{z}/{x}/{y}.png' });
    expect(csp).not.toMatch(/https?:/);
    expect(csp).not.toContain('__MAP_TILE_ORIGIN__');
  });

  for (const bad of [
    'ftp://t/{z}/{x}/{y}',
    'https://t;x/{z}',
    'https://t"x/{z}',
    'tiles/{z}',
  ]) {
    it(`refuses OP_MAP_TILE_URL=${bad}`, () => {
      const r = render({ OP_MAP_TILE_URL: bad });
      expect(r.status).not.toBe(0);
      expect(r.stderr).toContain('OP_MAP_TILE_URL');
    });
  }

  describe('direct upload to the bucket', () => {
    const on = { OP_UPLOAD_DIRECT: 'true', OP_STORAGE_URL: 's3://my-photos' };
    const tiles = 'https://tile.openstreetmap.org';
    const connect = (env: Record<string, string>) =>
      directive(policy(env), 'connect-src');

    it.each([
      ['unset', { OP_STORAGE_URL: 's3://my-photos' }],
      ['off', { ...on, OP_UPLOAD_DIRECT: 'false' }],
      ['on with local folders', { ...on, OP_STORAGE_URL: 'file:///data/store' }],
    ])('adds nothing while it is %s', (_name, env) => {
      expect(
        connect({ OP_STORAGE_S3_PUBLIC_ENDPOINT: 'https://files.example.org', ...env }),
      ).toBe(`connect-src 'self' ${tiles}`);
    });

    it('allows the public address the browser sends to, port included', () => {
      const env = {
        ...on,
        OP_STORAGE_S3_ENDPOINT: 'http://s3-local:9000',
        OP_STORAGE_S3_PUBLIC_ENDPOINT: 'http://files.example.org:4614/',
      };
      expect(connect(env)).toBe(
        `connect-src 'self' ${tiles} http://files.example.org:4614`,
      );
      expect(directive(policy(env), 'img-src')).not.toContain('files.example.org');
    });

    it('takes the store endpoint when no public one is set', () => {
      expect(
        connect({ ...on, OP_STORAGE_S3_ENDPOINT: 'https://192.0.2.7:9000/s3' }),
      ).toBe(`connect-src 'self' ${tiles} https://192.0.2.7:9000`);
    });

    // Amazon S3, no endpoint: the signed address names the bucket in the host for a DNS name, and
    // the path for one with a dot; a new bucket's global name may redirect to the regional one.
    it.each([
      [
        'us-east-1 by default',
        {},
        'https://my-photos.s3.amazonaws.com https://my-photos.s3.us-east-1.amazonaws.com',
      ],
      [
        'another region',
        { OP_STORAGE_S3_REGION: 'eu-south-1' },
        'https://my-photos.s3.amazonaws.com https://my-photos.s3.eu-south-1.amazonaws.com',
      ],
      [
        'a China region',
        { OP_STORAGE_S3_REGION: 'cn-north-1' },
        'https://my-photos.s3.cn-north-1.amazonaws.com.cn',
      ],
      [
        'a bucket name with a dot',
        { OP_STORAGE_URL: 's3://my.photos', OP_STORAGE_S3_REGION: 'eu-west-2' },
        'https://s3.amazonaws.com https://s3.eu-west-2.amazonaws.com',
      ],
    ])('names the Amazon S3 hosts for %s', (_name, env, hosts) => {
      expect(connect({ ...on, ...env })).toBe(`connect-src 'self' ${tiles} ${hosts}`);
    });

    it.each([
      ['OP_STORAGE_S3_PUBLIC_ENDPOINT', 'https://files;x'],
      ['OP_STORAGE_S3_PUBLIC_ENDPOINT', 'https://files.example.org"'],
      ['OP_STORAGE_S3_PUBLIC_ENDPOINT', 'files.example.org'],
      // Browsers do not match an IPv6 address written in a policy.
      ['OP_STORAGE_S3_ENDPOINT', 'http://[::1]:9000'],
      ['OP_STORAGE_URL', 's3://my photos'],
      ['OP_STORAGE_S3_REGION', 'eu west'],
      ['OP_UPLOAD_DIRECT', 'maybe'],
    ])('refuses %s=%s', (name, value) => {
      const r = render({ ...on, [name]: value });
      expect(r.status).not.toBe(0);
      expect(r.stderr).toContain(name);
    });
  });

  it('is sent on the app document; the share pages carry their own, without a third-party origin', () => {
    const locs = locations(nginxConf);
    expect(locs.get('= /index.html')).toContain('include /etc/nginx/edge.d/csp.conf;');
    for (const name of ['= /s', '^~ /s/']) {
      expect(locs.get(name), name).toContain(
        'include /etc/nginx/snippets/csp-share.conf;',
      );
      expect(locs.get(name), name).not.toContain('edge.d/csp.conf');
    }
    for (const [name, body] of locs)
      if (!['= /index.html', '= /s', '^~ /s/'].includes(name))
        expect(body, name).not.toContain('edge.d/csp.conf');
  });

  it('keeps the share page policy to this origin: no host, no map tile server, no template value', () => {
    const csp = shareCspConf.match(/Content-Security-Policy "([^"]+)"/)![1]!;
    expect(csp).not.toMatch(/https?:|\*|__[A-Z_]+__|unsafe-eval|script-src|default-src/);
    expect(directive(csp, 'img-src')).toBe("img-src 'self' data: blob:");
    expect(directive(csp, 'connect-src')).toBe("connect-src 'self'");
  });

  it('is the one SvelteKit hashes: script-src self, hash mode, no unsafe-inline', () => {
    const options = frontend('sveltekit.options.js');
    expect(options).toMatch(/csp:\s*\{[^}]*mode: 'hash'[^}]*'script-src': \['self'\]/s);
    expect(options).not.toContain('unsafe-inline');
  });

  it('keeps no inline script in the page template (the entrypoint rewrites it at start)', () => {
    const html = frontend('src/app.html');
    expect(html).not.toMatch(/<script>/);
    expect(html).toContain('<script src="/runtime-config.js"></script>');
  });

  it('serves the runtime config uncached, since the container rewrites it at start', () => {
    const cfg = locations(nginxConf).get('= /runtime-config.js')!;
    expect(cfg).toContain('no-store');
    expect(cfg).toContain('include /etc/nginx/snippets/security-headers.conf;');
  });
});

describe('the client address', () => {
  it('trusts no proxy unless OP_TRUSTED_PROXIES names one', () => {
    expect(render({}).edge['real-ip']).toBe('');
  });

  it('turns each entry into set_real_ip_from and reads the last untrusted X-Forwarded-For hop', () => {
    const r = render({ OP_TRUSTED_PROXIES: '10.0.0.0/8, caddy ,fd00::/8' });
    expect(r.status).toBe(0);
    expect(r.edge['real-ip']).toBe(
      'set_real_ip_from 10.0.0.0/8;\nset_real_ip_from caddy;\nset_real_ip_from fd00::/8;\n' +
        'real_ip_header X-Forwarded-For;\nreal_ip_recursive on;\n',
    );
  });

  for (const bad of [
    '10.0.0.1;',
    'a b;c',
    '10.0.0.1 } server {',
    '$x',
    'http://proxy',
    '-x',
  ]) {
    it(`refuses OP_TRUSTED_PROXIES entry ${JSON.stringify(bad)}`, () => {
      const r = render({ OP_TRUSTED_PROXIES: bad });
      expect(r.status).not.toBe(0);
      expect(r.stderr).toContain('OP_TRUSTED_PROXIES');
      expect(r.edge['real-ip'] ?? '').not.toContain('set_real_ip_from');
    });
  }

  it("sends the API one address and never appends to a visitor's own header", () => {
    expect(nginxConf).not.toContain('$proxy_add_x_forwarded_for');
    expect(gatewayConf).not.toContain('$proxy_add_x_forwarded_for');
    const sets = [...nginxConf.matchAll(/proxy_set_header X-Forwarded-For ([^;]+);/g)];
    expect(sets.length).toBeGreaterThanOrEqual(11);
    for (const m of sets) expect(m[1]).toBe('$remote_addr');
  });

  it('believes an outer X-Forwarded-Proto only from a proxy the realip module accepted', () => {
    expect(nginxConf).toContain(
      'map "$realip_remote_addr|$remote_addr" $via_trusted_proxy',
    );
    expect(nginxConf).toMatch(/"1:https"\s+https;/);
    expect(nginxConf).toMatch(/default\s+\$scheme;/);
    for (const text of [nginxConf, gatewayConf])
      expect(text).not.toMatch(/X-Forwarded-Proto \$(scheme|http_x_forwarded_proto)/);
  });
});

describe('the access log', () => {
  it('masks the token of a setup link in the logged path', () => {
    const map = nginxConf.match(
      /map \$request_uri \$logged_request_uri \{\n([\s\S]*?)\n\}/,
    )![1]!;
    expect(map).toContain('/(?:setup|unsubscribe)/)[^/?]+');
    expect(map).toContain('"${setup_head}***${setup_tail}"');
    // the rule that drops a sign-in code stays, after it
    expect(map.indexOf('(?:setup|unsubscribe)/')).toBeLessThan(map.indexOf('code='));
    expect(nginxConf).toContain(
      '\'"$request_method $logged_request_uri $server_protocol"',
    );
  });
});

describe('basic auth is gone', () => {
  it('leaves no auth_basic, htpasswd or login include in any nginx file or the entrypoint', () => {
    const files = [
      nginxConf,
      gatewayConf,
      headersConf,
      tlsConf,
      frontend('docker-entrypoint.sh'),
    ];
    for (const text of files)
      expect(text).not.toMatch(/auth_basic|htpasswd|BASIC_AUTH|auth\.d/);
  });
});

describe('the gateway admin check', () => {
  const rendered = render({ OP_GATEWAY_SUBPATHS: 'true' }).gateway!;

  it('puts auth_request on every proxied sub-path location, the websocket one included', () => {
    const proxied = [...locations(rendered)].filter(([, body]) =>
      body.includes('proxy_pass'),
    );
    const named = proxied.map(([name]) => name);
    expect(named).toEqual(
      expect.arrayContaining([
        '^~ /grafana/api/live/',
        '^~ /grafana/',
        '^~ /prometheus/',
        '^~ /mlflow/',
      ]),
    );
    for (const [name, body] of proxied) {
      if (name === '= /_op_admin') continue;
      expect(body, name).toContain('auth_request /_op_admin;');
      expect(body, name).toContain('error_page 401 = @op_signin;');
    }
  });

  it("asks the API's admin_check with the cookie and no body, internally", () => {
    const check = locations(rendered).get('= /_op_admin')!;
    expect(check).toContain('internal;');
    expect(check).toContain('proxy_pass $api_upstream/curation/auth/admin_check;');
    expect(check).toContain('proxy_pass_request_body off;');
    expect(check).toContain('proxy_set_header Content-Length "";');
    expect(check).toContain('proxy_set_header Cookie $http_cookie;');
    expect(check).toContain('proxy_set_header X-Forwarded-Proto $forwarded_proto;');
  });

  it('sends a signed-out visitor to the sign-in page and returns to the sub-path', () => {
    const signin = locations(rendered).get('@op_signin')!;
    expect(signin).toContain('return 302 /login?return_to=$request_uri;');
  });

  it('writes no sub-path location without it, and nothing when the gateway is off', () => {
    expect(gatewayConf).not.toMatch(
      /location \^~ \/(grafana|prometheus|mlflow)\/ \{(?![^}]*auth_request)/,
    );
    const off = render({}).gateway!;
    expect(off).not.toContain('proxy_pass');
  });
});

describe('API namespaces never serve the single-page-app shell', () => {
  // https://nginx.org/en/docs/http/ngx_http_core_module.html#location (regex locations match in
  // declaration order) and #try_files: only `location /` falls back to index.html.
  const strict = [
    'metrics',
    'health',
    'analyze',
    'detect',
    'embed',
    'faces',
    'search',
    'ocr',
    'query',
    'jobs',
    'persons',
    'internal',
    'ingest',
    'models',
  ];
  const guards = () =>
    [...locations(nginxConf)].filter(([, body]) =>
      body.includes('"code":"not_served_here"'),
    );
  const at = (text: string) => nginxConf.indexOf(text);

  it('answers a JSON 404 for the core inference namespaces and the API prefix itself', () => {
    const found = guards().find(([name]) => name.includes('metrics'));
    expect(found, 'a location answering not_served_here').toBeDefined();
    const [name, body] = found!;
    expect(name.startsWith('~ ')).toBe(true);
    for (const ns of strict) expect(name, ns).toContain(ns);
    expect(name).toContain('/curation$');
    expect(body).toContain('default_type application/json;');
    expect(body).toContain('return 404 ');
    expect(body).not.toContain('proxy_pass');
    expect(body).not.toContain('index.html');
    expect(body).toContain('include /etc/nginx/snippets/security-headers.conf;');
  });

  it('answers 404 not_served_here to every route of those namespaces in the rendered config, nothing more', () => {
    // GET /jobs and /persons answered the app shell and their writes 405 (P13-10); the namespaces
    // are the first path segments of the API's own route table (tests/test_nginx_not_served_namespaces.py)
    const rendered = render({});
    expect(rendered.status).toBe(0);
    const patterns = notServedPatterns(rendered.conf);
    const served = (p: string) => patterns.some((re) => re.test(p));
    for (const p of [
      '/jobs',
      '/jobs/7',
      '/persons',
      '/persons/cluster',
      '/persons/3/name',
      '/internal/ingest/v1/x',
      '/ingest',
      '/models/foo/status',
      '/models/foo/test',
      '/metrics',
      '/curation',
    ])
      expect(served(p), p).toBe(true);
    for (const p of [
      '/jobsite',
      '/personal',
      '/people',
      '/internals',
      '/curation/projects',
      '/',
      '/library',
    ])
      expect(served(p), p).toBe(false);
  });

  it('proxies the core /models paths the Models screen calls, and nothing else of /models', () => {
    // frontend/src/lib/api_models.ts calls these through coreApi(); the core /models API is one route
    // set (the CLI and clients use it), so the edge proxies exactly those paths with the general
    // location's settings and the 500 MB upload cap of src/routers/models_export.py.
    const { conf, status } = render({});
    expect(status).toBe(0);
    for (const p of [
      '/models/catalog',
      '/models/upload',
      '/models/exports',
      '/models/export/3f2a',
      '/models/',
      '/models/yolo_x/load',
      '/models/yolo_x/unload',
      '/models/yolo_x',
    ])
      expect(regexLocationAnswer(conf, p), p).toBe('proxy');
    for (const p of [
      '/models',
      '/models/yolo_x/status',
      '/models/yolo_x/test',
      '/models/yolo_x/export',
      '/models/yolo_x/suppression',
      '/models/a/b/c',
      '/modelsx',
      '/models/upload/x',
      '/detect',
      '/jobs',
    ])
      expect(regexLocationAnswer(conf, p), p).not.toBe('proxy');
    expect(regexLocationAnswer(conf, '/models/yolo_x/status')).toBe('not_served');
    const [, body] = [...locations(nginxConf)].find(([n]) => n.includes('/upload|'))!;
    expect(body).toMatch(/proxy_pass \$api_upstream;/);
    expect(body).toMatch(/proxy_read_timeout 120s;/);
    expect(body).toContain('client_max_body_size 512m;');
    expect(body).toContain('error_page 413 @model_too_large;');
    expect(body).toContain('proxy_set_header X-Forwarded-Proto $forwarded_proto;');
  });

  it('answers /ingest and /models with the same JSON 404 to a browser navigation, with no shell', () => {
    // The pre-projects bookmark redirect was deleted (94f78089de), so these two names are plain API
    // namespaces: no `Sec-Fetch-Mode` exception, no separate location.
    const [name, body] = guards().find(([n]) => n.includes('metrics'))!;
    expect(name).toContain('ingest');
    expect(name).toContain('models');
    expect(nginxConf).not.toContain('http_sec_fetch_mode');
    expect(body).not.toContain('index.html');
    expect(body).not.toContain('rewrite');
  });

  it('are declared before the static-asset regex location and the SPA fallback', () => {
    for (const [name] of guards()) {
      const head = nginxConf.indexOf(`location ${name}`);
      expect(head, name).toBeGreaterThan(0);
      expect(head, name).toBeLessThan(at('location / {'));
      expect(head, name).toBeLessThan(at('location ~* \\.(js|css'));
    }
  });

  it('proxies the metrics endpoint nowhere', () => {
    expect(nginxConf).not.toMatch(/proxy_pass[^;]*metrics/);
  });

  it('keeps the SPA fallback for client routes', () => {
    expect(locations(nginxConf).get('/')).toContain('try_files $uri $uri/ /index.html;');
  });
});
