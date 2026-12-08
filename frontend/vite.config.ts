import { realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
// vitest/config re-exports vite's defineConfig with the `test` block typed.
import { searchForWorkspaceRoot } from 'vite';
import { defineConfig } from 'vitest/config';

import svelteKitOptions from './sveltekit.options.js';

const fromHere = (path: string) => fileURLToPath(new URL(path, import.meta.url));

// Worktrees link frontend/node_modules to the main checkout's install. Vite
// serves a dependency only from allowed folders, and the link's real path is
// outside this checkout, so it is allowed explicitly (vite.dev/config/server-options
// #server-fs-allow). Setting `allow` turns off workspace-root detection, hence
// searchForWorkspaceRoot keeps the default.
const realNodeModules = realpathSync(fromHere('./node_modules'));

export default defineConfig({
  plugins: [tailwindcss(), sveltekit(svelteKitOptions)],
  // Vite's default envPrefix is 'VITE_' only, which silently drops
  // PUBLIC_TRITON_API_URL (api.ts reads import.meta.env.PUBLIC_TRITON_API_URL
  // directly) even though CLAUDE.md documents it as the way to point local
  // dev at a remote OpenProcessor.
  envPrefix: ['VITE_', 'PUBLIC_'],
  server: {
    port: 5173,
    host: '0.0.0.0',
    fs: { allow: [searchForWorkspaceRoot(process.cwd()), realNodeModules] },
  },
  preview: { port: 5181, host: '0.0.0.0' },
  // Vitest otherwise resolves Svelte's server build
  // (svelte/src/index-server.js), which throws
  // `lifecycle_function_unavailable` for `mount`/`unmount` — component
  // mount tests need the browser build under jsdom instead (test-audit
  // -2026-09-24.md §2.4). Scoped to `process.env.VITEST` so `vite build`
  // and `vite dev` still resolve the server/client builds normally.
  resolve: {
    alias: {
      $lib: fromHere('./src/lib'),
      $components: fromHere('./src/lib/components'),
      $stores: fromHere('./src/lib/stores'),
      // The API contract the backend generates; one copy, in this repository.
      $contracts: fromHere('../contracts'),
    },
    ...(process.env.VITEST ? { conditions: ['browser'] } : {}),
  },
  // Test Projects (vitest.dev/guide/projects; extends is on by default since
  // 5.0): jsdom is created once per test file, which was 34% of the time
  // for the files directly under src/lib. Those run in node; a file that
  // needs the DOM opts in with `// @vitest-environment jsdom`
  // (vitest.dev/guide/environment). Everything else keeps jsdom.
  test: {
    setupFiles: ['src/lib/test/setup.ts'],
    projects: [
      {
        test: {
          name: 'logic',
          environment: 'node',
          include: ['src/lib/*.test.ts'],
        },
      },
      {
        test: {
          name: 'dom',
          environment: 'jsdom',
          include: ['src/**/*.test.ts'],
          exclude: ['src/lib/*.test.ts', 'node_modules/**'],
        },
      },
    ],
  },
});
