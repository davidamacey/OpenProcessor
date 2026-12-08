import { describe, expect, it, vi } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { toastStore } from '$stores/toast.svelte';
import Button from './Button.svelte';

const btn = (props: Record<string, unknown>) =>
  mountUi(Button, { children: snip('<span>Save</span>'), ...props }).querySelector(
    'button',
  )!;

describe('Button', () => {
  it('is the md secondary control by default and never submits a form implicitly', () => {
    const b = btn({});
    expect(b.className).toContain('btn');
    expect(b.className).not.toContain('btn-primary');
    expect(b.getAttribute('type')).toBe('button');
  });

  it('maps the variants and the sm size onto the control-tier classes', () => {
    expect(btn({ variant: 'primary' }).className).toContain('btn-primary');
    expect(btn({ variant: 'danger' }).className).toContain('btn-danger');
    expect(btn({ variant: 'ghost' }).className).toContain('btn-ghost');
    expect(btn({ size: 'sm' }).className).toContain('btn-sm');
  });

  it('loading disables it, marks it busy and shows a spinner instead of the icon', () => {
    const onclick = vi.fn();
    const b = btn({ loading: true, icon: 'check', onclick });
    expect(b.disabled).toBe(true);
    expect(b.getAttribute('aria-busy')).toBe('true');
    expect(b.querySelector('svg')!.getAttribute('class')).toContain('animate-spin');
    b.click();
    expect(onclick).not.toHaveBeenCalled();
  });

  it('with an icon and no text is a square icon button that keeps its aria-label', () => {
    const b = mountUi(Button, { icon: 'x', 'aria-label': 'Close' }).querySelector(
      'button',
    )!;
    expect(b.className).toContain('btn-icon');
    expect(b.getAttribute('aria-label')).toBe('Close');
    expect(b.querySelector('svg')).not.toBeNull();
  });

  it('an icon-only button never shrinks below its square when a flex row is short of room', () => {
    const b = mountUi(Button, { icon: 'x', 'aria-label': 'Close' }).querySelector(
      'button',
    )!;
    expect(b.className).toContain('shrink-0');
  });

  it('an icon-only button without a title gets its aria-label as the tooltip', () => {
    const b = mountUi(Button, { icon: 'x', 'aria-label': 'Close' }).querySelector(
      'button',
    )!;
    expect(b.getAttribute('title')).toBe('Close');
  });

  it('keeps an explicit title, and a button with text gets no title of its own', () => {
    const explicit = mountUi(Button, {
      icon: 'x',
      'aria-label': 'Close',
      title: 'Close the panel',
    }).querySelector('button')!;
    expect(explicit.getAttribute('title')).toBe('Close the panel');
    expect(btn({ 'aria-label': 'Save the file' }).hasAttribute('title')).toBe(false);
  });

  it('calls onclick when enabled', () => {
    const onclick = vi.fn();
    btn({ onclick }).click();
    expect(onclick).toHaveBeenCalledOnce();
  });

  describe('disabledReason', () => {
    const mountReason = (props: Record<string, unknown>) => {
      const host = mountUi(Button, { children: snip('<span>Save</span>'), ...props });
      return { host, b: host.querySelector('button')! };
    };

    it('a disabled button with a reason says why: tooltip, description, aria-disabled', () => {
      const { host, b } = mountReason({
        disabled: true,
        disabledReason: 'Nothing changed',
      });
      expect(b.getAttribute('aria-disabled')).toBe('true');
      expect(b.title).toBe('Nothing changed');
      const id = b.getAttribute('aria-describedby');
      expect(id).toBeTruthy();
      expect(host.querySelector(`#${id}`)?.textContent).toBe('Nothing changed');
    });

    it('keeps the button focusable and hoverable, but a press does nothing', () => {
      const onclick = vi.fn();
      const { b } = mountReason({ disabled: true, disabledReason: 'Why', onclick });
      expect(b.disabled).toBe(false);
      b.click();
      expect(onclick).not.toHaveBeenCalled();
    });

    it('an enabled button ignores the reason', () => {
      const onclick = vi.fn();
      const { b } = mountReason({ disabledReason: 'Why', onclick });
      expect(b.hasAttribute('aria-disabled')).toBe(false);
      expect(b.hasAttribute('title')).toBe(false);
      expect(b.hasAttribute('aria-describedby')).toBe(false);
      b.click();
      expect(onclick).toHaveBeenCalledOnce();
    });

    it('adds no stray space after the button (it would show inside a parent row)', () => {
      const { host } = mountReason({ disabled: true, disabledReason: 'Why' });
      expect(host.firstElementChild!.tagName).toBe('BUTTON');
      expect(host.firstElementChild!.nextSibling).toBe(
        host.querySelector('span.btn-reason'),
      );
      expect(mountReason({}).host.textContent).toMatch(/Save$/);
    });

    it('keeps the reason as screen-reader text that is never drawn beside the button', () => {
      const { b, host } = mountReason({ disabled: true, disabledReason: 'Why' });
      const caption = host.querySelector('span.btn-reason')!;
      expect(caption.textContent).toBe('Why');
      expect(b.getAttribute('aria-describedby')).toBe(caption.id);
      const css = readFileSync(resolve(__dirname, '../../../app.css'), 'utf8');
      const rule = css.slice(css.indexOf('.btn-reason {'));
      expect(rule.slice(0, rule.indexOf('}'))).toContain('position: absolute');
      // a drawn caption (a hover: none override, or a parent that wraps for it) broke the viewer
      expect(css).not.toMatch(/:has\(> \.btn-reason\)/);
      expect(css).not.toMatch(/@media \(hover: none\)\s*\{\s*\.btn-reason/);
    });

    it('a press on it shows the reason as one toast, so a finger can read it', () => {
      toastStore.toasts = [];
      const { b } = mountReason({ disabled: true, disabledReason: 'Why' });
      b.click();
      b.click();
      expect(toastStore.toasts.map((t) => [t.kind, t.text])).toEqual([['info', 'Why']]);
    });

    it('a press on an enabled button shows no toast', () => {
      toastStore.toasts = [];
      mountReason({ disabledReason: 'Why' }).b.click();
      expect(toastStore.toasts).toEqual([]);
    });

    it('a disabled button without a reason stays natively disabled', () => {
      const { b } = mountReason({ disabled: true });
      expect(b.disabled).toBe(true);
    });

    it('a busy button is natively disabled even with a reason', () => {
      const { b } = mountReason({ loading: true, disabledReason: 'Why' });
      expect(b.disabled).toBe(true);
      expect(b.hasAttribute('title')).toBe(false);
    });
  });
});
