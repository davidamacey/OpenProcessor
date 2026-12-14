import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { sourceFiles } from '$lib/testing/sourceScan';

/**
 * Every network call goes through the API modules (`$lib/api*.ts`), which
 * carry the project scope, timeouts and error mapping. A raw `fetch(` in a
 * page or component bypasses all three.
 */
const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

describe('raw fetch', () => {
  it('is used only by the API modules', () => {
    const offenders = sourceFiles(srcRoot, 'app')
      .filter((f) => !/[\\/]lib[\\/]api[^\\/]*\.ts$/.test(f))
      .filter((f) => /\bfetch\(/.test(readFileSync(f, 'utf-8')))
      .map((f) => path.relative(srcRoot, f));
    expect(offenders).toEqual([]);
  });
});
