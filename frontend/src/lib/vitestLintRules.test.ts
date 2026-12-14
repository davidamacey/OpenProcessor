// @vitest-environment node
/**
 * The vitest lint rules of `eslint.config.js` (plan 20, G5) catch a test that cannot fail: each planted source
 * below is linted through ESLint's Node API (https://eslint.org/docs/latest/integrate/nodejs-api) with the repo's
 * own config and must raise the rule it plants.
 */
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ESLint } from 'eslint';
import { describe, expect, it } from 'vitest';

const frontend = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

async function ruleIds(body: string): Promise<string[]> {
  const eslint = new ESLint({ cwd: frontend });
  const source = `import { describe, expect, it } from 'vitest';\ndescribe('planted', () => {\n${body}\n});\n`;
  const [result] = await eslint.lintText(source, {
    filePath: path.join(frontend, 'src/lib/planted.test.ts'),
  });
  return result!.messages.map((m) => m.ruleId ?? 'parse error');
}

describe('the vitest lint rules', () => {
  it('flag a test with no expect', async () => {
    expect(await ruleIds(`it('does nothing', () => {});`)).toContain(
      'vitest/expect-expect',
    );
  });

  it('flag a disabled test', async () => {
    expect(await ruleIds(`it.skip('off', () => { expect(1).toBe(1); });`)).toContain(
      'vitest/no-disabled-tests',
    );
  });

  it('flag a focused test', async () => {
    expect(await ruleIds(`it.only('alone', () => { expect(1).toBe(1); });`)).toContain(
      'vitest/no-focused-tests',
    );
  });

  it('flag an expect with no matcher', async () => {
    expect(await ruleIds(`it('dangles', () => { expect(1); });`)).toContain(
      'vitest/valid-expect',
    );
  });

  it('accept the helpers that assert for the test and the message form of expect', async () => {
    const found = await ruleIds(
      `it('checks', () => { expectRejected(1); pin(2); expect(3, 'three').toBe(3); });`,
    );
    expect(found.filter((id) => id.startsWith('vitest/'))).toEqual([]);
  });
});
