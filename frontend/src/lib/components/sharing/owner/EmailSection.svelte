<script lang="ts">
  /**
   * Which emails about sharing the signed-in person gets (an album shared with them, photos added,
   * a comment, a partner). The kinds, their labels and help are served; a switch applies at once.
   * While the server has no mail account, the served sentence says that nothing is sent.
   */
  import { onMount } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { NotificationPref, NotificationPrefs } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getNotifications, putNotifications } from '$lib/api_sharing';
  import { ReadState } from '$lib/sharing/readState.svelte';
  import { toastStore } from '$stores/toast.svelte';

  const prefs = new ReadState<NotificationPrefs>((s) => getNotifications(s));
  let busy = $state(false);

  onMount(() => {
    void prefs.load();
    return () => prefs.dispose();
  });

  async function change(p: NotificationPref, email: boolean): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      prefs.set(await putNotifications({ changes: [{ kind: p.kind, email }] }));
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await prefs.load(true);
    } finally {
      busy = false;
    }
  }
</script>

<Section title="Email" description="Choose which sharing events send you an email.">
  <div class="flex flex-col gap-3" data-testid="email-section">
    {#if prefs.status === 'loading'}
      <div data-testid="email-loading"><Skeleton lines={4} /></div>
    {:else if prefs.status === 'failed' || !prefs.data}
      <ErrorState
        title="Your email settings did not load"
        error={prefs.error}
        onretry={() => void prefs.load()}
      />
    {:else}
      {#if prefs.data.sentence}
        <p
          class="flex items-start gap-2 rounded-control border border-line bg-surface-2 p-3 text-meta text-fg-1"
          data-testid="email-sentence"
        >
          <Icon name="info" size={16} class="mt-0.5 shrink-0 text-fg-3" />
          {prefs.data.sentence}
        </p>
      {/if}
      <ul class="flex flex-col gap-3">
        {#each prefs.data.prefs as p (p.kind)}
          <li>
            <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
              <input
                type="checkbox"
                class="mt-1"
                checked={p.email}
                disabled={busy}
                data-testid="email-pref"
                onchange={(e) => void change(p, e.currentTarget.checked)}
              />
              <span>
                {p.label}
                <span class="block text-meta text-fg-2">{p.help}</span>
              </span>
            </label>
          </li>
        {/each}
      </ul>
    {/if}
  </div>
</Section>
