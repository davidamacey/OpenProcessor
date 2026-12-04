/**
 * One visit to a link: the key is posted once (in a body, never in a path), a refusal shows the
 * server's own sentence, the password step keeps the lock's seconds, a reload resumes through the
 * cookie (the read of the link, no key).
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';

const api = vi.hoisted(() => ({
  openLink: vi.fn(),
  sendLinkPassword: vi.fn(),
  getLinkView: vi.fn(),
}));
vi.mock('$lib/api_sharing', () => api);

import { LinkVisit } from './linkVisit.svelte';

const VIEW = { link_id: 'l1', title: 'Portugal 2019' };
const refused = (status: number, detail: string) =>
  new ApiError(status, '/curation/s/open', { detail });

beforeEach(() => {
  for (const fn of Object.values(api)) fn.mockReset();
});

describe('opening with a key', () => {
  it('posts the key once, tells the page the link id, and shows the link', async () => {
    api.openLink.mockResolvedValue({
      link_id: 'l1',
      needs_password: false,
      title: 'Portugal 2019',
    });
    api.getLinkView.mockResolvedValue(VIEW);
    const opened = vi.fn();
    const visit = new LinkVisit(opened);
    await visit.start({ kind: 'key', key: 'k-secret' });
    expect(api.openLink).toHaveBeenCalledTimes(1);
    expect(api.openLink).toHaveBeenCalledWith({ key: 'k-secret', slug: null });
    expect(opened).toHaveBeenCalledWith('l1');
    expect(visit.phase).toBe('open');
    expect(visit.view).toBe(VIEW);
  });

  it('does not keep the key: a retry after the answer has nothing to send again', async () => {
    api.openLink.mockResolvedValue({ link_id: 'l1', needs_password: false, title: null });
    api.getLinkView.mockResolvedValue(VIEW);
    const visit = new LinkVisit();
    await visit.start({ kind: 'key', key: 'k-secret' });
    await visit.retry();
    expect(api.openLink).toHaveBeenCalledTimes(1);
  });

  it('keeps the key for a retry while the open itself failed in transit', async () => {
    api.openLink
      .mockRejectedValueOnce(new ApiError(502, '/x', { detail: 'Bad gateway' }))
      .mockResolvedValue({ link_id: 'l1', needs_password: false, title: null });
    api.getLinkView.mockResolvedValue(VIEW);
    const visit = new LinkVisit();
    await visit.start({ kind: 'key', key: 'k-secret' });
    expect(visit.phase).toBe('failed');
    await visit.retry();
    expect(api.openLink).toHaveBeenLastCalledWith({ key: 'k-secret', slug: null });
    expect(visit.phase).toBe('open');
  });

  it('asks for the password when the link has one, and reads the link after it', async () => {
    api.openLink.mockResolvedValue({ link_id: 'l1', needs_password: true, title: null });
    api.sendLinkPassword.mockResolvedValue({
      link_id: 'l1',
      needs_password: false,
      title: 'P',
    });
    api.getLinkView.mockResolvedValue(VIEW);
    const visit = new LinkVisit();
    await visit.start({ kind: 'key', key: 'k' });
    expect(visit.phase).toBe('password');
    expect(api.getLinkView).not.toHaveBeenCalled();
    await visit.submitPassword('correct horse');
    expect(api.sendLinkPassword).toHaveBeenCalledWith('l1', {
      password: 'correct horse',
    });
    expect(visit.phase).toBe('open');
  });
});

describe('a refusal', () => {
  it.each([
    [404, 'This link cannot be opened'],
    [410, 'This link has expired'],
  ])('shows the served sentence of a %i', async (status, title) => {
    api.openLink.mockRejectedValue(
      refused(status, 'Served: ask the sender for a new link.'),
    );
    const visit = new LinkVisit();
    await visit.start({ kind: 'slug', slug: 'portugal-2019' });
    expect(visit.phase).toBe('refused');
    expect(visit.refusal).toEqual({
      status,
      title,
      text: 'Served: ask the sender for a new link.',
    });
  });

  it('is a failure with a retry, not a refusal, for a server error', async () => {
    api.openLink.mockRejectedValue(new ApiError(500, '/x', { detail: 'Broken' }));
    const visit = new LinkVisit();
    await visit.start({ kind: 'slug', slug: 'portugal-2019' });
    expect(visit.phase).toBe('failed');
    expect(visit.refusal).toBeNull();
  });
});

describe('resuming after a reload', () => {
  it('reads the link through the cookie and posts nothing', async () => {
    api.getLinkView.mockResolvedValue(VIEW);
    const visit = new LinkVisit();
    await visit.start({ kind: 'resume', linkId: 'l1' });
    expect(api.openLink).not.toHaveBeenCalled();
    expect(api.getLinkView).toHaveBeenCalledWith('l1');
    expect(visit.phase).toBe('open');
  });

  it('a 404 (the cookie is gone) shows the served "open the link again" sentence', async () => {
    api.getLinkView.mockRejectedValue(refused(404, 'Open the link you were sent again.'));
    const visit = new LinkVisit();
    await visit.start({ kind: 'resume', linkId: 'l1' });
    expect(visit.phase).toBe('refused');
    expect(visit.refusal?.text).toBe('Open the link you were sent again.');
  });
});

describe('the password step', () => {
  async function atPassword(): Promise<LinkVisit> {
    api.openLink.mockResolvedValue({ link_id: 'l1', needs_password: true, title: null });
    const visit = new LinkVisit();
    await visit.start({ kind: 'slug', slug: 'portugal-2019' });
    return visit;
  }

  it('shows a wrong password as the served sentence and stays on the form', async () => {
    const visit = await atPassword();
    api.sendLinkPassword.mockRejectedValue(refused(401, 'That password is not right.'));
    await visit.submitPassword('nope');
    expect(visit.phase).toBe('password');
    expect(visit.passwordError).toBe('That password is not right.');
    expect(visit.lock.open).toBe(false);
  });

  it('keeps the served lock sentence and the seconds left, and sends nothing while locked', async () => {
    const visit = await atPassword();
    const locked = new ApiError(429, '/x', { detail: 'Too many tries. Wait a while.' });
    locked.retryAfterSeconds = 900;
    api.sendLinkPassword.mockRejectedValue(locked);
    await visit.submitPassword('nope');
    expect(visit.passwordError).toBe('Too many tries. Wait a while.');
    expect(visit.lock.secondsLeft).toBe(900);
    await visit.submitPassword('again');
    expect(api.sendLinkPassword).toHaveBeenCalledTimes(1);
  });

  it('a link revoked meanwhile is a refusal, not a wrong password', async () => {
    const visit = await atPassword();
    api.sendLinkPassword.mockRejectedValue(refused(404, 'This link is gone.'));
    await visit.submitPassword('x');
    expect(visit.phase).toBe('refused');
  });
});
