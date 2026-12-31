/**
 * Runs the real docker-entrypoint.sh against the real nginx files of this folder in a temporary
 * tree, the way the container would at start, so a test reads what nginx would be given. No
 * container and no nginx binary are needed: the script's absolute paths are pointed at the tree.
 */
import { spawnSync } from 'node:child_process';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const root = process.cwd();
const read = (name: string) => readFileSync(path.resolve(root, name), 'utf-8');

export const entrypoint = read('docker-entrypoint.sh');
export const nginxConf = read('nginx.conf');
export const gatewayConf = read('nginx-gateway.conf');
export const headersConf = read('nginx-security-headers.conf');
export const tlsConf = read('nginx-tls.conf');
export const cspConf = read('nginx-csp.conf');
export const shareCspConf = read('nginx-csp-share.conf');

export interface Rendered {
  status: number | null;
  stderr: string;
  stdout: string;
  /** nginx.conf after the entrypoint's substitutions. */
  conf: string;
  /** The gateway sub-path locations, or null when the entrypoint refused to write them. */
  gateway: string | null;
  /** A file of the served folder after the entrypoint ran. */
  html: (name: string) => string;
  /** The files the entrypoint writes into edge.d, by name (null: not written). */
  edge: Record<'listen' | 'real-ip' | 'hsts' | 'csp', string | null>;
}

const maybe = (file: string) => (existsSync(file) ? readFileSync(file, 'utf-8') : null);

export interface RenderOptions {
  /** Mount a certificate and its key (`'both'`) or only one of them. */
  certificate?: 'both' | 'cert-only' | 'key-only';
  /** Files to put in the served folder first (name to content); read back with `html`. */
  htmlFiles?: Record<string, string>;
  /** nginx.conf as the entrypoint finds it; the real file by default. */
  confText?: string;
  /** Mode of the mounted certificate folder, set after its files are written. */
  tlsMode?: number;
}

export function render(
  env: Record<string, string>,
  options: RenderOptions = {},
): Rendered {
  const { certificate, htmlFiles = {}, confText = nginxConf, tlsMode } = options;
  const dir = mkdtempSync(path.join(tmpdir(), 'nginx-edge-'));
  const html = path.join(dir, 'html');
  const gatewayDir = path.join(dir, 'gateway.d');
  const edgeDir = path.join(dir, 'edge.d');
  const snippets = path.join(dir, 'snippets');
  const tlsDir = path.join(dir, 'op_tls');
  for (const d of [html, gatewayDir, snippets, tlsDir]) mkdirSync(d);
  const conf = path.join(dir, 'default.conf');
  writeFileSync(conf, confText);
  for (const [name, text] of Object.entries(htmlFiles))
    writeFileSync(path.join(html, name), text);
  writeFileSync(path.join(snippets, 'gateway-subpaths.conf'), gatewayConf);
  writeFileSync(path.join(snippets, 'tls.conf'), tlsConf);
  writeFileSync(path.join(snippets, 'csp.conf'), cspConf);
  if (certificate === 'both' || certificate === 'cert-only')
    writeFileSync(path.join(tlsDir, 'fullchain.pem'), 'certificate\n');
  if (certificate === 'both' || certificate === 'key-only')
    writeFileSync(path.join(tlsDir, 'privkey.pem'), 'key\n');
  if (tlsMode !== undefined) chmodSync(tlsDir, tlsMode);
  const patched = entrypoint
    .replaceAll('/usr/share/nginx/html', html)
    .replaceAll('/etc/nginx/conf.d/default.conf', conf)
    .replaceAll('/etc/nginx/gateway.d', gatewayDir)
    .replaceAll('/etc/nginx/edge.d', edgeDir)
    .replaceAll('/run/secrets/op_tls', tlsDir)
    .replaceAll('/etc/nginx/snippets/', `${snippets}/`);
  const r = spawnSync('sh', ['-c', patched], {
    env: { PATH: process.env.PATH ?? '', ...env },
    encoding: 'utf-8',
  });
  const pages = new Map(
    readdirSync(html).map((name) => [name, readFileSync(path.join(html, name), 'utf-8')]),
  );
  const rendered: Rendered = {
    status: r.status,
    stderr: r.stderr,
    stdout: r.stdout,
    conf: readFileSync(conf, 'utf-8'),
    html: (name) => {
      const text = pages.get(name);
      if (text === undefined) throw new Error(`the entrypoint left no ${name}`);
      return text;
    },
    gateway: maybe(path.join(gatewayDir, 'gateway-subpaths.conf')),
    edge: {
      listen: maybe(path.join(edgeDir, 'listen.conf')),
      'real-ip': maybe(path.join(edgeDir, 'real-ip.conf')),
      hsts: maybe(path.join(edgeDir, 'hsts.conf')),
      csp: maybe(path.join(edgeDir, 'csp.conf')),
    },
  };
  chmodSync(tlsDir, 0o700); // a folder nobody may read cannot be removed
  rmSync(dir, { recursive: true });
  return rendered;
}

/** Every `location` of a config text, name to body (one level: no nested braces). */
export function locations(text: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const m of text.matchAll(/^\s*location ([^{]+)\{([^}]*)\}/gm))
    out.set(m[1]!.trim(), m[2]!);
  return out;
}

/**
 * The regular expressions nginx matches a request path against for each `location ~ ...` of a
 * rendered config whose body answers `return 404 ... not_served_here` (the API namespaces the app
 * origin does not proxy). A path is matched the way nginx does: the first match in file order wins,
 * and the entrypoint has filled in its runtime values.
 */
export function notServedPatterns(renderedConf: string): RegExp[] {
  return [...renderedConf.matchAll(/^\s*location ~ ([^\n{]+) \{([\s\S]*?)\n\s*\}/gm)]
    .filter((m) => m[2]!.includes('"code":"not_served_here"'))
    .map((m) => new RegExp(m[1]!.trim()));
}

/**
 * What the regular-expression locations of a rendered config do with a request path: nginx tries
 * them in file order and the first match wins (prefix and exact locations are not modelled, the
 * docs and share locations are not asked here). `proxy` is a location that passes to the API,
 * `not_served` the JSON 404, `none` no regex location at all.
 * https://nginx.org/en/docs/http/ngx_http_core_module.html#location
 */
export function regexLocationAnswer(
  renderedConf: string,
  requestPath: string,
): 'proxy' | 'not_served' | 'none' {
  for (const m of renderedConf.matchAll(
    /^\s*location ~ ([^\n{]+) \{([\s\S]*?)\n\s*\}/gm,
  )) {
    if (!new RegExp(m[1]!.trim()).test(requestPath)) continue;
    if (m[2]!.includes('"code":"not_served_here"')) return 'not_served';
    return m[2]!.includes('proxy_pass') ? 'proxy' : 'none';
  }
  return 'none';
}
