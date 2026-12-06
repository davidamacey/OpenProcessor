import { flushSync } from 'svelte';
import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import PasswordInputHarness from './PasswordInputHarness.test.svelte';

const q = <T extends HTMLElement>(el: HTMLElement, id: string) =>
  el.querySelector<T>(`[data-testid="${id}"]`)!;

function mount(props: Record<string, unknown> = {}) {
  const el = mountUi(PasswordInputHarness, props);
  return {
    el,
    input: q<HTMLInputElement>(el, 'pw'),
    toggle: q<HTMLButtonElement>(el, 'pw-toggle'),
  };
}

describe('PasswordInput', () => {
  it('starts hidden and shows the text while the toggle is pressed', () => {
    const { input, toggle } = mount();
    expect(input.type).toBe('password');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');
    toggle.click();
    flushSync();
    expect(input.type).toBe('text');
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
    toggle.click();
    flushSync();
    expect(input.type).toBe('password');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');
  });

  it('keeps one accessible name in both states, as a toggle button must', () => {
    const { toggle } = mount();
    expect(toggle.getAttribute('aria-label')).toBe('Show password');
    toggle.click();
    flushSync();
    expect(toggle.getAttribute('aria-label')).toBe('Show password');
  });

  it('names the toggle after its own field when a form has two', () => {
    const { toggle } = mount({ showLabel: 'Show new password' });
    expect(toggle.getAttribute('aria-label')).toBe('Show new password');
  });

  it('is a real button that never submits the form, so Enter and Space work', () => {
    const { toggle } = mount();
    expect(toggle.tagName).toBe('BUTTON');
    expect(toggle.type).toBe('button');
    expect(toggle.getAttribute('aria-controls')).toBe('pw-field');
  });

  it('keeps the autofill and anti-correction attributes in both states', () => {
    const { input, toggle } = mount({ autocomplete: 'new-password' });
    for (let i = 0; i < 2; i++) {
      expect(input.getAttribute('autocomplete')).toBe('new-password');
      expect(input.getAttribute('spellcheck')).toBe('false');
      expect(input.getAttribute('autocapitalize')).toBe('none');
      expect(input.getAttribute('autocorrect')).toBe('off');
      toggle.click();
      flushSync();
    }
  });

  it('hides the text again when the form is submitted', () => {
    const { el, input, toggle } = mount();
    toggle.click();
    flushSync();
    expect(input.type).toBe('text');
    el.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    flushSync();
    expect(input.type).toBe('password');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');
  });

  it('binds the typed value and passes the other input attributes through', () => {
    const { el, input, toggle } = mount({ disabled: true });
    expect(input.disabled).toBe(true);
    expect(toggle.disabled).toBe(true);
    input.disabled = false;
    input.value = 'correct horse battery staple';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(q(el, 'pw-echo').textContent).toBe('correct horse battery staple');
  });
});
