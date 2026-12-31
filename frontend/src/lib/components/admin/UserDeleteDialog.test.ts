import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { adminUser } from './testSupport';
import UserDeleteDialog from './UserDeleteDialog.svelte';

const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const handlers = () => ({
  ondelete: vi.fn(),
  oncancelDeletion: vi.fn(),
  onclose: vi.fn(),
});

describe('UserDeleteDialog', () => {
  it('asks with the served count of libraries and photos', () => {
    const h = handlers();
    mountUi(UserDeleteDialog, { user: adminUser(), busy: false, ...h });
    expect(q('delete-counts')!.textContent).toContain('2 libraries');
    expect(q('delete-counts')!.textContent).toContain('12,400 photos');
    const confirm = document.body.querySelector<HTMLButtonElement>(
      '[role="dialog"] button.btn-danger',
    )!;
    confirm.click();
    expect(h.ondelete).toHaveBeenCalledOnce();
  });

  it('a person being deleted shows the served day and offers to cancel it', () => {
    const h = handlers();
    mountUi(UserDeleteDialog, {
      user: adminUser({
        state: 'deleting',
        state_label: 'Being deleted',
        delete_after: '2026-12-08',
        delete_cancellable: true,
      }),
      busy: false,
      ...h,
    });
    expect(q('delete-date')!.textContent).toContain('Dec 8, 2026');
    expect(q('delete-date')!.textContent).toContain('2 libraries');
    q('delete-cancel')!.click();
    expect(h.oncancelDeletion).toHaveBeenCalledOnce();
    expect(h.ondelete).not.toHaveBeenCalled();
  });

  it('offers no cancel once the time to cancel is over', () => {
    mountUi(UserDeleteDialog, {
      user: adminUser({ state: 'deleting', delete_after: '2026-12-08' }),
      busy: false,
      ...handlers(),
    });
    expect(q('delete-date')!.textContent).toContain('can no longer be canceled');
    expect(q('delete-cancel')).toBeNull();
    expect(q('delete-done')).not.toBeNull();
  });
});
