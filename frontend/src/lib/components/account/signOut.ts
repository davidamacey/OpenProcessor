import { navigateAway } from '$lib/api';
import { logout } from '$lib/api_account';
import { apiErrorText } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';

/** Ends this session; the page then leaves by a full navigation (to the provider's end-session
 *  address when the session came from it), so no store keeps this person's data. */
export async function signOut(): Promise<void> {
  try {
    const answer = await logout();
    navigateAway(answer?.end_session_url ?? '/login');
  } catch (e) {
    toastStore.error(`Could not sign out: ${apiErrorText(e)}`);
  }
}
