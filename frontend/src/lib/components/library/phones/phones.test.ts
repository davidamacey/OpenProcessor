import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { ApiError } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';
import type { PhoneDevice, PhoneScreenWords } from '$contracts/ts/libraryWire';

const getPhoneDevices = vi.fn();
const forgetPhoneDevice = vi.fn();
const getPhoneConnect = vi.fn();
const connectDevice = vi.fn();
const startPhonePairing = vi.fn();
const getPhonePairing = vi.fn();
const decidePhonePairing = vi.fn();
vi.mock('$lib/api_libraryPhones', () => ({
  getPhoneDevices: (...a: unknown[]) => getPhoneDevices(...a),
  forgetPhoneDevice: (...a: unknown[]) => forgetPhoneDevice(...a),
  getPhoneConnect: (...a: unknown[]) => getPhoneConnect(...a),
  connectDevice: (...a: unknown[]) => connectDevice(...a),
  startPhonePairing: (...a: unknown[]) => startPhonePairing(...a),
  getPhonePairing: (...a: unknown[]) => getPhonePairing(...a),
  decidePhonePairing: (...a: unknown[]) => decidePhonePairing(...a),
}));
vi.mock('$lib/sse', () => ({ subscribeCurationEvents: () => ({ close: vi.fn() }) }));
vi.mock('$lib/library/qrMatrix', () => ({
  qrDrawing: (text: string) => ({ size: 21, path: `M0 0h1v1h-1z-${text.length}` }),
}));

import ConnectDevicePage from './ConnectDevicePage.svelte';
import ConnectPhoneDialog from './ConnectPhoneDialog.svelte';
import ConnectPhoneEntry from './ConnectPhoneEntry.svelte';
import ForgetPhoneDialog from './ForgetPhoneDialog.svelte';
import PhoneRow from './PhoneRow.svelte';
import PhonesPage from '../../../../routes/p/[project]/library/phones/+page.svelte';
import { announceLibraryChanged } from '$lib/library/libraryChanges';

const sentinels = stubSentinels();

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const device = (over: Partial<PhoneDevice> = {}): PhoneDevice => ({
  device_id: 'dev-1',
  name: "Anna's iPhone",
  platform: 'ios',
  os_version: '18.2',
  app_version: '1.0.0',
  created_at: '2026-11-01T08:00:00Z',
  last_seen_at: '2026-11-30T21:40:12Z',
  last_backup_at: '2026-11-30T21:40:11Z',
  backed_up: 18240,
  waiting: 12,
  failed: 3,
  processing: 0,
  processing_note: null,
  not_stored: 0,
  not_stored_note: null,
  last_error: 'The photo was too large',
  settings: {},
  state: 'failing',
  state_label: 'Stuck on three photos',
  in_flight: 0,
  pass_total: 0,
  pass_state: 'idle',
  pass_started_at: null,
  ...over,
});
const words: PhoneScreenWords = {
  forget_body: 'Served: forgetting ends the key and keeps the photos.',
  connect_help: 'Served: scan this with the app',
  connect_copy_help: 'Served: or type the address in the app',
};
const devices = (list: PhoneDevice[], over: Record<string, unknown> = {}) => ({
  devices: list,
  next_cursor: null,
  total: list.length,
  total_capped: false,
  total_unknown: false,
  feed_lag_s: 0,
  feed_sentence: null,
  words,
  ...over,
});
const click = (el: Element | null) => {
  (el as HTMLElement).click();
  flushSync();
};

beforeEach(() => {
  vi.clearAllMocks();
});

describe('PhoneRow', () => {
  it('shows the served state word, the formatted counts and the last error', () => {
    const root = mountUi(PhoneRow, { device: device(), onforget: vi.fn() });
    expect(root.textContent).toContain('Stuck on three photos');
    expect(root.textContent).toContain("Anna's iPhone");
    expect(root.textContent).toContain('18,240');
    expect(root.querySelector('[data-testid="phone-last-error"]')?.textContent).toContain(
      'The photo was too large',
    );
  });

  it('says "Never" and shows no error line for a phone that has not backed up', () => {
    const root = mountUi(PhoneRow, {
      device: device({ last_backup_at: null, last_error: null }),
      onforget: vi.fn(),
    });
    expect(
      root.querySelector('[data-testid="phone-last-backup"]')?.textContent?.trim(),
    ).toBe('Never');
    expect(root.querySelector('[data-testid="phone-last-error"]')).toBeNull();
  });

  it('shows "Backing up N of M" while a pass runs, the served numbers as they are', () => {
    const root = mountUi(PhoneRow, {
      device: device({ pass_state: 'running', in_flight: 7, pass_total: 28 }),
      onforget: vi.fn(),
    });
    expect(root.querySelector('[data-testid="phone-pass"]')?.textContent?.trim()).toBe(
      'Backing up 7 of 28',
    );
  });

  it('says "Waiting for the phone" when the pass is deferred, and nothing when idle', () => {
    const deferred = mountUi(PhoneRow, {
      device: device({ pass_state: 'deferred' }),
      onforget: vi.fn(),
    });
    expect(
      deferred.querySelector('[data-testid="phone-pass"]')?.textContent?.trim(),
    ).toBe('Waiting for the phone');
    const idle = mountUi(PhoneRow, { device: device(), onforget: vi.fn() });
    expect(idle.querySelector('[data-testid="phone-pass"]')).toBeNull();
  });

  it('says how many photos the server is still processing, with its served note', () => {
    const root = mountUi(PhoneRow, {
      device: device({
        processing: 3,
        processing_note: 'The photo engine is not running. Your photos are safe.',
        state: 'processing',
        state_label: 'Processing on the server',
      }),
      onforget: vi.fn(),
    });
    expect(root.textContent).toContain('Processing on the server');
    expect(root.querySelector('[data-testid="phone-processing"]')?.textContent).toContain(
      '3',
    );
    expect(
      root.querySelector('[data-testid="phone-processing-note"]')?.textContent,
    ).toContain('Your photos are safe.');
    expect(root.querySelector('.chip-info')?.textContent).toContain(
      'Processing on the server',
    );
  });

  it('says how many photos the server did not store, with its served note', () => {
    const root = mountUi(PhoneRow, {
      device: device({ not_stored: 2, not_stored_note: 'The photo could not be read.' }),
      onforget: vi.fn(),
    });
    expect(root.querySelector('[data-testid="phone-not-stored"]')?.textContent).toContain(
      '2',
    );
    expect(
      root.querySelector('[data-testid="phone-not-stored-note"]')?.textContent,
    ).toContain('could not be read');
  });

  it('shows no processing or not-stored note when the server has none', () => {
    const root = mountUi(PhoneRow, { device: device(), onforget: vi.fn() });
    expect(root.querySelector('[data-testid="phone-processing-note"]')).toBeNull();
    expect(root.querySelector('[data-testid="phone-not-stored-note"]')).toBeNull();
  });

  it('shows when the phone was last seen beside its last backup', () => {
    const root = mountUi(PhoneRow, { device: device(), onforget: vi.fn() });
    expect(root.querySelector('[data-testid="phone-last-seen"]')?.textContent).toContain(
      '2026',
    );
  });

  it('hands the phone to the forget callback', () => {
    const onforget = vi.fn();
    const root = mountUi(PhoneRow, { device: device(), onforget });
    click(root.querySelector('[data-testid="phone-forget"]'));
    expect(onforget).toHaveBeenCalledWith(
      expect.objectContaining({ device_id: 'dev-1' }),
    );
  });
});

describe('the Phones page', () => {
  it('shows a skeleton, then every served phone', async () => {
    getPhoneDevices.mockResolvedValue(
      devices([
        device(),
        device({ device_id: 'dev-2', name: 'Old phone', state_label: 'Quiet' }),
      ]),
    );
    const root = mountUi(PhonesPage);
    expect(root.querySelector('[data-testid="phones-loading"]')).not.toBeNull();
    await settle();
    expect(root.querySelectorAll('[data-testid="phone-row"]')).toHaveLength(2);
    expect(root.textContent).toContain('Quiet');
  });

  it('shows the empty state with a next step', async () => {
    getPhoneDevices.mockResolvedValue(devices([]));
    const root = mountUi(PhonesPage);
    await settle();
    expect(root.querySelector('[data-testid="empty-state"]')).not.toBeNull();
    expect(root.querySelector('[data-testid="phone-row"]')).toBeNull();
  });

  it('shows the served failure with a retry that reads again', async () => {
    getPhoneDevices.mockRejectedValueOnce(new Error('The server is busy'));
    const root = mountUi(PhonesPage);
    await settle();
    expect(
      root.querySelector('[data-testid="error-state-message"]')?.textContent,
    ).toContain('The server is busy');
    getPhoneDevices.mockResolvedValue(devices([device()]));
    click(root.querySelector('[data-testid="error-state"] button'));
    await settle();
    expect(root.querySelectorAll('[data-testid="phone-row"]')).toHaveLength(1);
  });

  it('shows the served refusal of the built-in library with no Retry and no way to connect', async () => {
    getPhoneDevices.mockRejectedValue(
      new ApiError(
        409,
        'library/phone/devices',
        {
          detail: {
            error: 'project_reserved',
            message: "'core' is the built-in library and cannot be paired with a phone",
          },
        },
        'refused',
      ),
    );
    const root = mountUi(PhonesPage);
    await settle();
    expect(
      root.querySelector('[data-testid="error-state-message"]')?.textContent,
    ).toContain('built-in library');
    expect(root.querySelector('[data-testid="error-state"] button')).toBeNull();
    expect(root.querySelector('[data-testid="phones-connect"]')).toBeNull();
  });

  it('shows the served feed sentence when the feed is held back', async () => {
    getPhoneDevices.mockResolvedValue(
      devices([device()], {
        feed_lag_s: 90,
        feed_sentence: 'New photos reach phones late.',
      }),
    );
    const root = mountUi(PhonesPage);
    await settle();
    expect(
      root.querySelector('[data-testid="phones-feed-sentence"]')?.textContent,
    ).toContain('New photos reach phones late.');
  });

  it('pages with the served cursor', async () => {
    getPhoneDevices.mockResolvedValueOnce(devices([device()], { next_cursor: 'c2' }));
    const root = mountUi(PhonesPage);
    await settle();
    getPhoneDevices.mockResolvedValueOnce(
      devices([device({ device_id: 'dev-2', name: 'Two' })]),
    );
    sentinels.enter();
    await settle();
    expect(getPhoneDevices).toHaveBeenLastCalledWith('c2', expect.anything());
    expect(root.querySelectorAll('[data-testid="phone-row"]')).toHaveLength(2);
  });

  it('shows the served counts again when the library changes, with no reload', async () => {
    vi.useFakeTimers();
    try {
      getPhoneDevices
        .mockResolvedValueOnce(
          devices([device({ waiting: 28, failed: 0, last_error: null })]),
        )
        .mockResolvedValue(
          devices([device({ waiting: 13, failed: 4, last_error: 'Clip refused' })]),
        );
      const root = mountUi(PhonesPage);
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
      expect(root.querySelector('[data-testid="phone-last-error"]')).toBeNull();

      announceLibraryChanged();
      await vi.advanceTimersByTimeAsync(2_000);
      flushSync();

      expect(
        root.querySelector('[data-testid="phone-last-error"]')?.textContent,
      ).toContain('Clip refused');
      expect(root.textContent).toContain('13');
    } finally {
      vi.useRealTimers();
    }
  });

  it('says the numbers may be behind when a refresh fails, and keeps the rows', async () => {
    vi.useFakeTimers();
    try {
      getPhoneDevices
        .mockResolvedValueOnce(devices([device()]))
        .mockRejectedValue(new Error('The server is busy'));
      const root = mountUi(PhonesPage);
      await vi.advanceTimersByTimeAsync(0);
      announceLibraryChanged();
      await vi.advanceTimersByTimeAsync(2_000);
      flushSync();
      expect(root.querySelectorAll('[data-testid="phone-row"]')).toHaveLength(1);
      expect(
        root.querySelector('[data-testid="phones-refresh-error"]')?.textContent,
      ).toContain('The server is busy');
    } finally {
      vi.useRealTimers();
    }
  });

  it('forgets a phone after the question: the row leaves the list', async () => {
    getPhoneDevices.mockResolvedValue(devices([device()]));
    forgetPhoneDevice.mockResolvedValue(device());
    const root = mountUi(PhonesPage);
    await settle();
    click(root.querySelector('[data-testid="phone-forget"]'));
    expect(document.body.textContent).toContain(words.forget_body);
    const confirm = [...document.querySelectorAll('[role="dialog"] button')].find(
      (b) => b.textContent?.trim() === 'Forget phone',
    );
    expect(forgetPhoneDevice).not.toHaveBeenCalled();
    click(confirm ?? null);
    await settle();
    expect(forgetPhoneDevice).toHaveBeenCalledWith('dev-1');
    expect(root.querySelector('[data-testid="phone-row"]')).toBeNull();
  });
});

describe('ForgetPhoneDialog', () => {
  it('asks the served question and holds no sentence of its own', () => {
    mountUi(ForgetPhoneDialog, {
      device: device(),
      words,
      onforgot: vi.fn(),
      onclose: vi.fn(),
    });
    expect(document.body.textContent).toContain(words.forget_body);
    expect(document.body.textContent).not.toContain('its key is ended');
  });

  it('shows the served refusal and keeps the phone when forgetting fails', async () => {
    forgetPhoneDevice.mockRejectedValue(new Error('The key service is down'));
    const onforgot = vi.fn();
    mountUi(ForgetPhoneDialog, { device: device(), words, onforgot, onclose: vi.fn() });
    const confirm = [...document.querySelectorAll('[role="dialog"] button')].find(
      (b) => b.textContent?.trim() === 'Forget phone',
    );
    click(confirm ?? null);
    await settle();
    expect(
      document.querySelector('[data-testid="forget-failure"]')?.textContent,
    ).toContain('The key service is down');
    expect(onforgot).not.toHaveBeenCalled();
  });
});

const PAIRING_CODE = 'Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG';
const pairingView = (over: Record<string, unknown> = {}) => ({
  pairing_id: 'p-1',
  state: 'open',
  device_name: null,
  platform: null,
  expires_at: '2099-12-06T15:05:00Z',
  poll_after_s: 1,
  ...over,
});
const claimed = pairingView({
  state: 'waiting',
  device_name: "Anna's iPhone",
  platform: 'ios',
});
const byId = (id: string) => document.querySelector(`[data-testid="${id}"]`);

describe('ConnectPhoneDialog', () => {
  beforeEach(() => {
    startPhonePairing.mockReset();
    getPhonePairing.mockReset();
    decidePhonePairing.mockReset();
    startPhonePairing.mockResolvedValue({ ...pairingView(), code: PAIRING_CODE });
    getPhonePairing.mockResolvedValue(pairingView());
  });

  it('draws the code of the served payload and shows the same text', async () => {
    const payload = { server_url: 'https://photos.example.org', library: 'holiday' };
    getPhoneConnect.mockResolvedValue({ ...payload, local_ca: null, pin: null });
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    mountUi(ConnectPhoneDialog, { words, onclose: vi.fn() });
    await settle();
    expect(document.querySelector('[data-testid="connect-qr"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="connect-server"]')?.textContent).toBe(
      payload.server_url,
    );
    expect(document.body.textContent).toContain(words.connect_help);
    expect(document.body.textContent).toContain(words.connect_copy_help);
    expect(document.querySelector('[data-testid="local-ca"]')).toBeNull();
    const success = vi.spyOn(toastStore, 'success');
    click(document.querySelector('[data-testid="connect-copy"]'));
    await settle();
    expect(startPhonePairing).toHaveBeenCalledWith('holiday');
    expect(writeText).toHaveBeenCalledWith(
      JSON.stringify({ ...payload, pairing: PAIRING_CODE }),
    );
    expect(success).toHaveBeenCalled();
  });

  it('with a local authority shows the served steps and the certificate code, and the connect code carries the key', async () => {
    const payload = {
      server_url: 'https://192.0.2.20:5185',
      library: 'holiday',
      pin: 'BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc=',
    };
    const local_ca = {
      ca_url: 'https://192.0.2.20:5185/trust/ca.pem',
      title: 'Served: trust this server first',
      intro: 'Served: the app cannot connect until you trust it',
      ios_steps: ['Served ios one', 'Served ios two'],
      android_steps: ['Served android one'],
    };
    getPhoneConnect.mockResolvedValue({ ...payload, local_ca });
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    mountUi(ConnectPhoneDialog, { words, onclose: vi.fn() });
    await settle();
    const section = document.querySelector('[data-testid="local-ca"]')!;
    expect(section.textContent).toContain(local_ca.title);
    expect(section.textContent).toContain(local_ca.intro);
    expect(section.querySelectorAll('[data-testid="local-ca-ios"] li')).toHaveLength(2);
    expect(section.querySelectorAll('[data-testid="local-ca-android"] li')).toHaveLength(
      1,
    );
    expect(section.textContent).toContain('Served ios two');
    const link = section.querySelector('a[data-testid="local-ca-link"]');
    expect(link?.getAttribute('href')).toBe(local_ca.ca_url);
    expect(section.querySelector('[data-testid="local-ca-qr"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="connect-qr"]')).not.toBeNull();
    click(document.querySelector('[data-testid="connect-copy"]'));
    await settle();
    expect(writeText).toHaveBeenCalledWith(
      JSON.stringify({ ...payload, pairing: PAIRING_CODE }),
    );
  });

  it('shows the served failure instead of a code', async () => {
    getPhoneConnect.mockRejectedValue(new Error('No public address is set'));
    mountUi(ConnectPhoneDialog, { words, onclose: vi.fn() });
    await settle();
    expect(document.querySelector('[data-testid="connect-qr"]')).toBeNull();
    expect(document.body.textContent).toContain('No public address is set');
    expect(startPhonePairing).not.toHaveBeenCalled();
  });

  describe('approving the phone here', () => {
    const open = async () => {
      vi.useFakeTimers();
      getPhoneConnect.mockResolvedValue({
        server_url: 'https://photos.example.org',
        library: 'holiday',
        local_ca: null,
        pin: null,
      });
      mountUi(ConnectPhoneDialog, { words, onclose: vi.fn() });
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
    };
    const next = async () => {
      await vi.advanceTimersByTimeAsync(1000);
      flushSync();
    };

    it('names the phone that scanned the code and approves it', async () => {
      getPhonePairing.mockResolvedValueOnce(claimed);
      decidePhonePairing.mockResolvedValue({ ...claimed, state: 'approved' });
      await open();
      expect(byId('connect-qr')).not.toBeNull();
      expect(byId('pairing-waiting')).toBeNull();
      await next();
      expect(byId('connect-qr')).toBeNull();
      expect(byId('connect-copy')).toBeNull();
      expect(byId('pairing-device')?.textContent).toBe("Anna's iPhone");
      expect(byId('pairing-waiting')?.textContent).toContain('iPhone');
      expect(document.activeElement).toBe(byId('pairing-waiting'));
      click(byId('pairing-approve'));
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
      expect(decidePhonePairing).toHaveBeenCalledWith('p-1', 'approve');
      expect(byId('pairing-approved')?.textContent).toContain("Anna's iPhone");
      getPhonePairing.mockResolvedValueOnce({ ...claimed, state: 'connected' });
      await next();
      expect(byId('pairing-connected')?.textContent).toContain("Anna's iPhone");
      vi.useRealTimers();
    });

    it('denies the phone and offers a new code', async () => {
      getPhonePairing.mockResolvedValueOnce(claimed);
      decidePhonePairing.mockResolvedValue({ ...claimed, state: 'denied' });
      await open();
      await next();
      click(byId('pairing-deny'));
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
      expect(decidePhonePairing).toHaveBeenCalledWith('p-1', 'deny');
      expect(byId('pairing-ended')?.textContent).toContain(
        "You turned Anna's iPhone away",
      );
      startPhonePairing.mockResolvedValue({
        ...pairingView({ pairing_id: 'p-2' }),
        code: 'N'.repeat(32),
      });
      click(byId('pairing-new-code'));
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
      expect(startPhonePairing).toHaveBeenCalledTimes(2);
      expect(byId('connect-qr')).not.toBeNull();
      vi.useRealTimers();
    });

    it('says the code ran out and offers a new one', async () => {
      getPhonePairing.mockResolvedValueOnce(pairingView({ state: 'expired' }));
      await open();
      await next();
      expect(byId('pairing-ended')?.textContent).toContain('The code ran out');
      expect(byId('connect-qr')).toBeNull();
      vi.useRealTimers();
    });

    it('keeps the plain code and offers to confirm here when the pairing could not be made', async () => {
      startPhonePairing.mockRejectedValue(new Error('That library is not yours'));
      await open();
      expect(byId('connect-qr')).not.toBeNull();
      expect(byId('pairing-error')?.textContent).toContain('That library is not yours');
      expect(byId('pairing-retry')).not.toBeNull();
      startPhonePairing.mockResolvedValue({ ...pairingView(), code: PAIRING_CODE });
      click(byId('pairing-retry'));
      await vi.advanceTimersByTimeAsync(0);
      flushSync();
      expect(byId('pairing-unavailable')).toBeNull();
      vi.useRealTimers();
    });
  });
});

describe('ConnectPhoneEntry', () => {
  it('opens the same connect dialog, with the served words of the Phones list', async () => {
    getPhoneDevices.mockResolvedValue(devices([]));
    getPhoneConnect.mockResolvedValue({
      server_url: 'https://photos.example.org',
      library: 'holiday',
      local_ca: null,
      pin: null,
    });
    mountUi(ConnectPhoneEntry, {});
    await settle();
    expect(document.querySelector('[data-testid="connect-phone-dialog"]')).toBeNull();
    click(document.querySelector('[data-testid="connect-phone-open"]'));
    await settle();
    expect(document.querySelector('[data-testid="connect-phone-dialog"]')).not.toBeNull();
    expect(document.body.textContent).toContain(words.connect_help);
  });

  it('offers no pairing where the server refuses it, and shows the served refusal', async () => {
    getPhoneDevices.mockRejectedValue(
      new ApiError(
        409,
        'library/phone/devices',
        {
          detail: {
            error: 'project_reserved',
            message: "'core' is the built-in library and cannot be paired with a phone",
          },
        },
        'refused',
      ),
    );
    const root = mountUi(ConnectPhoneEntry, {});
    await settle();
    expect(root.querySelector('[data-testid="connect-phone-open"]')).toBeNull();
    expect(
      root.querySelector('[data-testid="error-state-message"]')?.textContent,
    ).toContain('built-in library');
    expect(root.querySelector('[data-testid="error-state"] button')).toBeNull();
  });

  it('shows a read that failed with a retry that reads again', async () => {
    getPhoneDevices.mockRejectedValueOnce(new Error('down'));
    const root = mountUi(ConnectPhoneEntry, {});
    await settle();
    expect(root.querySelector('[data-testid="connect-phone-open"]')).toBeNull();
    getPhoneDevices.mockResolvedValue(devices([]));
    click(root.querySelector('[data-testid="error-state"] button'));
    await settle();
    expect(root.querySelector('[data-testid="connect-phone-open"]')).not.toBeNull();
  });
});

describe('ConnectDevicePage', () => {
  const params = {
    device_name: "Anna's iPhone",
    platform: 'ios',
    challenge: 'c'.repeat(43),
    state: 'k3j9x',
    library: 'holiday',
  };

  it('names the device and library, then opens the served address', async () => {
    connectDevice.mockResolvedValue({
      redirect: 'io.example.app://connect?code=abc&state=k3j9x',
    });
    const navigate = vi.fn();
    const root = mountUi(ConnectDevicePage, { params, complete: true, navigate });
    expect(root.querySelector('[data-testid="connect-device-name"]')?.textContent).toBe(
      "Anna's iPhone",
    );
    expect(
      root.querySelector('[data-testid="connect-device-library"]')?.textContent,
    ).toBe('holiday');
    click(root.querySelector('[data-testid="connect-device"]'));
    await settle();
    expect(connectDevice).toHaveBeenCalledWith({
      device_name: "Anna's iPhone",
      platform: 'ios',
      challenge: params.challenge,
      state: 'k3j9x',
      project: 'holiday',
    });
    expect(navigate).toHaveBeenCalledWith(
      'io.example.app://connect?code=abc&state=k3j9x',
    );
    expect(root.querySelector('[data-testid="connect-done"]')).not.toBeNull();
  });

  it('has a way out: a back link and one primary action when the address is incomplete', () => {
    const root = mountUi(ConnectDevicePage, { params, complete: false });
    expect(root.querySelector('[data-testid="page-back"]')?.textContent).toContain(
      'Home', // the one table of back targets names '/' Home (372f6d9c4)
    );
    const primary = root.querySelector('[data-testid="connect-open-app"]');
    expect(primary?.textContent?.trim()).toBe('Open the app');
    expect(primary?.getAttribute('href')).toBe('/');
    expect(root.textContent).toContain('This page needs the app');
  });

  it('shows the served refusal and offers Try again', async () => {
    connectDevice.mockRejectedValue(new Error('Sign in again to connect a phone'));
    const navigate = vi.fn();
    const root = mountUi(ConnectDevicePage, { params, complete: true, navigate });
    click(root.querySelector('[data-testid="connect-device"]'));
    await settle();
    expect(root.textContent).toContain('Sign in again to connect a phone');
    expect(root.querySelector('[data-testid="connect-device"]')?.textContent).toContain(
      'Try again',
    );
    expect(navigate).not.toHaveBeenCalled();
  });

  it('asks to start again from the app when the address lacks a value', () => {
    const root = mountUi(ConnectDevicePage, { params, complete: false });
    expect(root.querySelector('[data-testid="connect-device"]')).toBeNull();
    expect(root.textContent).toContain('This page needs the app');
  });
});
