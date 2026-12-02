import adapter from '@sveltejs/adapter-static';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';

// SvelteKit 3 reads its options from the sveltekit() plugin in vite.config.ts;
// eslint imports this same object so the parser sees the same preprocessors.
// The `$lib`, `$components`, `$stores` and `$contracts` import aliases are not
// kit options (`kit.alias` is deprecated): vite.config.ts resolves them for
// vite and vitest, tsconfig.json `paths` for the type checker.
/** @type {import('@sveltejs/kit/vite').Config} */
const options = {
  preprocess: vitePreprocess(),
  adapter: adapter({
    pages: 'build',
    assets: 'build',
    fallback: 'index.html',
    precompress: false,
    strict: true,
  }),
  // Poll _app/version.json so the `updated` store flips after a deploy;
  // SvelteKit then does a full-page load on the next failed navigation.
  version: { pollInterval: 60_000 },
  // The script policy of the app's document. SvelteKit hashes the inline script it writes into the
  // page (adapter-static serves one prerendered fallback, so the hashes go in a meta tag) and lists
  // each hash in script-src, so no inline script runs without one. Everything else (styles, images,
  // frames, HSTS) is sent by nginx, because the map's tile server is a deployment setting that does
  // not exist at build (frontend/nginx-csp.conf, nginx-security-headers.conf).
  // https://svelte.dev/docs/kit/configuration#csp
  csp: {
    mode: 'hash',
    directives: { 'script-src': ['self'] },
  },
};

export default options;
