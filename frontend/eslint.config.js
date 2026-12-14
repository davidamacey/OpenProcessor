import js from '@eslint/js';
import vitest from '@vitest/eslint-plugin';
import svelte from 'eslint-plugin-svelte';
import globals from 'globals';
import ts from 'typescript-eslint';
import svelteConfig from './sveltekit.options.js';

/** Svelte 5 rune globals — visible in .svelte.ts modules too. */
const runes = {
  $state: 'readonly',
  $derived: 'readonly',
  $effect: 'readonly',
  $props: 'readonly',
  $bindable: 'readonly',
  $inspect: 'readonly',
  $host: 'readonly',
};

export default ts.config(
  {
    ignores: [
      'build/',
      '.svelte-kit/',
      'node_modules/',
      'diagnostics/',
      'static/',
      'scripts/',
      // The stubbed e2e suite's own gitignored per-project venv
      // (scripts/run-e2e.mjs) — vendors Playwright's driver JS. Once it
      // exists on disk (after running `npm run test:e2e` once), `npm run
      // lint` would otherwise scan thousands of unrelated vendored files.
      'e2e/.venv/',
      // Local agent worktrees, gitignored evidence and Stryker's sandbox copies.
      '.claude/',
      'artifacts_local/',
      '.stryker-tmp/',
      'reports/',
      // Docusaurus docs site — its own package.json/tsconfig/eslint story
      // (or none), not part of this SvelteKit app's lint surface.
      'docs-site/',
    ],
  },
  {
    // A disable comment that no longer suppresses anything hides nothing and misleads the next reader; ESLint
    // reports it as a warning unless told otherwise
    // (https://eslint.org/docs/latest/use/configure/rules#report-unused-eslint-disable-comments).
    linterOptions: { reportUnusedDisableDirectives: 'error' },
  },
  js.configs.recommended,
  ...ts.configs.recommended,
  ...svelte.configs.recommended,
  {
    languageOptions: {
      globals: { ...globals.browser, ...globals.node, ...runes },
    },
    rules: {
      // The codebase leans on `catch (e) { toast((e as Error).message) }` and
      // narrows API payloads by hand; `any` is not the tool of choice here,
      // but unused-vars should stay advisory for intentional _-prefixed args.
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_', caughtErrors: 'none' },
      ],
    },
  },
  {
    // eslint-plugin-svelte 3 + typescript-eslint 8's parser needs the
    // project's own sveltekit.options.js (for preprocessors) to parse both
    // .svelte files and .svelte.ts/.svelte.js rune modules — without it,
    // typescript-eslint's parser chokes on Svelte 5 rune syntax in a
    // `.svelte.ts` file ("Parsing error: Unexpected token {").
    files: ['**/*.svelte', '**/*.svelte.ts', '**/*.svelte.js'],
    languageOptions: { parserOptions: { parser: ts.parser, svelteConfig } },
  },
  {
    // A vitest test that cannot fail (no expect), one switched off or one left focused hides a regression:
    // plugin docs https://github.com/vitest-dev/eslint-plugin-vitest/tree/main/docs/rules
    files: ['**/*.test.ts', '**/*.spec.ts'],
    plugins: { vitest },
    rules: {
      'vitest/expect-expect': [
        'error',
        { assertFunctionNames: ['expect', 'expect*', 'pin'] },
      ],
      'vitest/no-disabled-tests': 'error',
      'vitest/no-focused-tests': 'error',
      'vitest/valid-expect': ['error', { maxArgs: 2 }], // expect(value, 'message') is vitest's own form
    },
  },
);
