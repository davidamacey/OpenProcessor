/**
 * The person menu's sharing act for the owner of a library: keep this person out of every share
 * (never proposed to another library, never named in one). It applies at once and offers Undo.
 */
import type { MenuItem } from '$components/ui/Menu.svelte';
import type { Person } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { putShareOptout } from '$lib/api_sharing';
import { toastStore } from '$stores/toast.svelte';

const UNDO_TTL_MS = 8000;

async function setOptout(
  personId: string,
  neverShare: boolean,
  name: string,
): Promise<void> {
  try {
    await putShareOptout(personId, { never_share: neverShare });
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return;
  }
  toastStore.push({
    kind: 'success',
    text: neverShare
      ? `${name} is kept out of every share`
      : `${name} can be named in shares again`,
    ttl_ms: UNDO_TTL_MS,
    action: {
      label: 'Undo',
      run: () => void setOptout(personId, !neverShare, name),
    },
  });
}

export function personShareItems(person: Person): MenuItem[] {
  return [
    {
      id: 'never-share',
      label: 'Never share this person',
      icon: 'ban',
      testid: 'person-menu-never-share',
      onselect: () =>
        void setOptout(person.person_id, true, person.name ?? 'This person'),
    },
  ];
}
