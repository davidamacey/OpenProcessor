/** The sections of the person's own account: one list for the page that shows them and the
 *  settings nav that offers them. `id` is the `?tab=` value; the first is the page's default. */
export const ACCOUNT_TABS = [
  { id: 'profile', label: 'Profile', keywords: 'name email picture language' },
  { id: 'sign-in', label: 'Sign-in', keywords: 'password passkeys security two-factor' },
  { id: 'sessions', label: 'Sessions', keywords: 'devices signed in security' },
  { id: 'api-keys', label: 'API keys', keywords: 'tokens access developer' },
  { id: 'email', label: 'Email', keywords: 'notifications sharing messages' },
  { id: 'groups', label: 'Groups', keywords: 'family friends share people' },
  { id: 'locked-folder', label: 'Locked folder', keywords: 'pin private hidden' },
  { id: 'activity', label: 'Activity', keywords: 'history recent log' },
] as const;
export type AccountTabId = (typeof ACCOUNT_TABS)[number]['id'];

/** The tab a `?tab=` value names; the default one for anything else. */
export function accountTabOf(value: string | null): AccountTabId {
  return ACCOUNT_TABS.find((t) => t.id === value)?.id ?? ACCOUNT_TABS[0].id;
}
