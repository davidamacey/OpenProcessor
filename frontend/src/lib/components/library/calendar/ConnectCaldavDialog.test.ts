import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import ConnectCaldavDialog from './ConnectCaldavDialog.svelte';

const connectCaldav = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  connectCaldav: (...a: unknown[]) => connectCaldav(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement = HTMLInputElement>(id: string) =>
  document.querySelector<T>(`[data-testid="${id}"]`)!;
const type = (id: string, value: string) => {
  const input = q(id);
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};
const fill = () => {
  type('caldav-server', 'https://dav.example.org/');
  type('caldav-username', 'anna');
  type('caldav-password', 'app-pass');
};

beforeEach(() => {
  connectCaldav.mockReset();
  document.body.innerHTML = '';
});

describe('ConnectCaldavDialog', () => {
  it('stays off until the three fields are filled, then sends them', async () => {
    connectCaldav.mockResolvedValue({ display_name: 'anna @ dav.example.org' });
    const onconnected = vi.fn();
    mountUi(ConnectCaldavDialog, { onclose: vi.fn(), onconnected });
    const send = q<HTMLButtonElement>('caldav-connect');
    expect(send.disabled).toBe(true);
    fill();
    expect(send.disabled).toBe(false);
    send.click();
    await settle();
    expect(connectCaldav).toHaveBeenCalledWith({
      server_url: 'https://dav.example.org/',
      username: 'anna',
      password: 'app-pass',
    });
    expect(onconnected).toHaveBeenCalled();
  });

  it('shows the served sentence for a refused password and does not keep it', async () => {
    connectCaldav.mockRejectedValue(
      new ApiError(422, '/caldav', {
        detail: 'The server refused the user name or password',
      }),
    );
    const onconnected = vi.fn();
    mountUi(ConnectCaldavDialog, { onclose: vi.fn(), onconnected });
    fill();
    q<HTMLButtonElement>('caldav-connect').click();
    await settle();
    expect(q('caldav-error').textContent).toContain(
      'The server refused the user name or password',
    );
    expect(q('caldav-password').value).toBe('');
    expect(q('caldav-username').value).toBe('anna');
    expect(onconnected).not.toHaveBeenCalled();
  });

  it('says what a reconnect needs, naming the account', () => {
    mountUi(ConnectCaldavDialog, {
      account: { display_name: 'anna @ dav.example.org' },
      onclose: vi.fn(),
      onconnected: vi.fn(),
    });
    const text = document.body.textContent!;
    expect(text).toContain('Reconnect anna @ dav.example.org');
    expect(text).toContain('same server address and user name');
  });
});
