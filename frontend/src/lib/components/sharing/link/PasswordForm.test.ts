import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import PasswordForm from './PasswordForm.svelte';
import { LinkVisit } from './linkVisit.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`)!;

function visitWith(over: Partial<LinkVisit> = {}): LinkVisit {
  const visit = new LinkVisit();
  visit.linkId = 'l1';
  Object.assign(visit, over);
  return visit;
}

describe('PasswordForm', () => {
  it('hides the password until Show is pressed, and says what each press does', () => {
    const el = mountUi(PasswordForm, { visit: visitWith() });
    const input = q(el, 'link-password') as HTMLInputElement;
    const toggle = q(el, 'link-password-toggle');
    expect(input.type).toBe('password');
    expect(toggle.getAttribute('aria-label')).toBe('Show password');
    expect(toggle.getAttribute('aria-pressed')).toBe('false');
    toggle.click();
    flushSync();
    expect(input.type).toBe('text');
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
  });

  it('sends the typed password and nothing else', () => {
    const visit = visitWith();
    const send = vi.spyOn(visit, 'submitPassword').mockResolvedValue();
    const el = mountUi(PasswordForm, { visit });
    const input = q(el, 'link-password') as HTMLInputElement;
    input.value = 'correct horse';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    el.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    expect(send).toHaveBeenCalledWith('correct horse');
  });

  it('shows a served error as an alert', () => {
    const el = mountUi(PasswordForm, {
      visit: visitWith({ passwordError: 'That password is not right.' }),
    });
    expect(q(el, 'link-password-error').textContent).toContain(
      'That password is not right.',
    );
    expect(q(el, 'link-password-error').getAttribute('role')).toBe('alert');
  });

  it('while locked turns the field and the button off and counts the time left', () => {
    const visit = visitWith({ passwordError: 'Too many tries.' });
    visit.lock.set(125);
    const el = mountUi(PasswordForm, { visit });
    expect((q(el, 'link-password') as HTMLInputElement).disabled).toBe(true);
    expect(q(el, 'link-password-lock').textContent).toContain('2m 05s');
    const submit = el.querySelector<HTMLButtonElement>('button[type=submit]')!;
    expect(submit.getAttribute('aria-disabled')).toBe('true');
    expect(submit.title).toBe('The password is locked for now.');
  });
});
