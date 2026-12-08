<script lang="ts">
  /**
   * Locked folder: whether a PIN is set, and the button to set or change it (after a fresh proof).
   * Moving photos in and out is on the library's own screen.
   */
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import { getAccount, setPin, type AccountView } from '$lib/api_account';
  import { accountAct } from './accountAct';
  import PinDialog from './PinDialog.svelte';

  interface Props {
    account: AccountView;
    onsaved: (view: AccountView) => void;
  }
  let { account, onsaved }: Props = $props();
  let open = $state(false);
  let busy = $state(false);

  async function save(pin: string): Promise<void> {
    busy = true;
    const done = await accountAct(() => setPin({ pin }), 'PIN saved');
    if (done) {
      open = false;
      try {
        onsaved(await getAccount());
      } catch {
        // The PIN is saved; the status line shows it on the next read.
      }
    }
    busy = false;
  }
</script>

<Section
  title="Locked folder"
  description="A few photos can stay behind a PIN. The PIN opens the folder after you have signed in."
>
  <p class="mb-3 text-body text-fg-1" data-testid="pin-status">
    {account.user.has_pin ? 'A PIN is set.' : 'No PIN is set yet.'}
  </p>
  <Button variant="primary" onclick={() => (open = true)} data-testid="pin-open">
    {account.user.has_pin ? 'Change PIN' : 'Set a PIN'}
  </Button>
</Section>

{#if open}
  <PinDialog
    changing={account.user.has_pin}
    {busy}
    onsubmit={(p) => void save(p)}
    oncancel={() => (open = false)}
  />
{/if}
