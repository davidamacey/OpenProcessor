import type { PageLoad } from './$types';

/** What the app put in the address when it opened this page (RFC 8252 section 4). */
export interface ConnectParams {
  device_name: string;
  platform: string;
  challenge: string;
  state: string;
  library: string;
}

const KEYS = ['device_name', 'platform', 'challenge', 'state', 'library'] as const;

export const load: PageLoad = ({ url }) => {
  const read = (key: string): string => url.searchParams.get(key) ?? '';
  const params = Object.fromEntries(
    KEYS.map((k) => [k, read(k)]),
  ) as unknown as ConnectParams;
  return { params, complete: KEYS.every((k) => params[k] !== '') };
};
