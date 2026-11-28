/**
 * The endpoint form's provider, JSON mode and temperature rows: the
 * provider select carries the served options, the provider's served
 * defaults show under it, and an emptied temperature is sent as null
 * ("none": the server leaves it out).
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { bodyFixture, schemaFixture } from '$lib/test/fixtures/vlm';
import type { VlmEndpointBody } from '$lib/types_vlm';
import VlmEndpointForm from './VlmEndpointForm.svelte';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;

function render(body: VlmEndpointBody, onchange = vi.fn()) {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(VlmEndpointForm, {
    target,
    props: {
      schema: schemaFixture(),
      body,
      report: null,
      list: null,
      catalog: null,
      onchange,
    },
  });
  flushSync();
  const adv = target.querySelector<HTMLInputElement>('[data-testid="show-advanced"]')!;
  adv.click();
  flushSync();
  return onchange;
}

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target?.remove();
});

describe('VlmEndpointForm provider rows', () => {
  it('offers the served providers and shows the selected one defaults', () => {
    render(bodyFixture({ provider: 'anthropic' }));
    const opts = [...target.querySelectorAll('option')].map((o) => o.value);
    expect(opts).toContain('anthropic');
    expect(
      target.querySelector('[data-testid="vlm-provider-defaults"]')?.textContent,
    ).toMatch(/JSON mode off.*temperature\s+none \(not sent\)/s);
  });

  it('sends null when the temperature is cleared', () => {
    const onchange = render(bodyFixture({ temperature: 0.5 }));
    const input = target.querySelector<HTMLInputElement>(
      'input[type="number"][step="any"][max="2"]',
    )!;
    input.value = '';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('temperature', null);
  });
});

describe('VlmEndpointForm read-only view', () => {
  function renderReadonly(body: VlmEndpointBody) {
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(VlmEndpointForm, {
      target,
      props: {
        schema: schemaFixture(),
        body,
        report: null,
        list: null,
        catalog: null,
        readonly: true,
        apiKeyLabel: 'The key this installation was set up with',
        onchange: vi.fn(),
      },
    });
    flushSync();
  }

  it('shows values as words with no disabled control and no raw key reference', () => {
    renderReadonly(
      bodyFixture({ api_key_ref: 'env:OP_VLM_API_KEY', allow_external: false }),
    );
    expect(
      target.querySelector('select, textarea, input:not([data-testid="show-advanced"])'),
    ).toBeNull();
    expect(target.querySelector('[disabled]')).toBeNull();
    const text = target.textContent!;
    expect(text).toContain('The key this installation was set up with');
    expect(text).not.toContain('OP_VLM_API_KEY');
    expect(
      target.querySelector('[data-testid="vlm-readonly-note"]')!.textContent,
    ).toContain('Clone the endpoint');
  });

  it('puts every read-only term and value inside a description list (axe dlitem)', () => {
    renderReadonly(bodyFixture({}));
    const terms = target.querySelectorAll('dt, dd');
    expect(terms.length).toBeGreaterThan(0);
    for (const el of terms) expect(el.closest('dl')).not.toBeNull();
  });
});
