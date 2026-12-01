<script lang="ts">
  /**
   * The texts of a page the server lets the person change (a title, a caption), each limited to
   * the length the server serves for its box. A text is saved on its own; the server's sentence
   * is shown under the text it refused.
   */
  import Button from '$components/ui/Button.svelte';
  import type { PrintText } from '$contracts/ts/libraryWire';
  import { TEXT_LABELS } from './printWords';

  interface Props {
    texts: readonly PrintText[];
    /** Sends one text; resolves with the server's sentence when it refuses, or null when it took it. */
    save: (textId: string, text: string) => Promise<string | null>;
  }
  let { texts, save }: Props = $props();

  const editable = $derived(texts.filter((t) => t.editable));
  let typed = $state<Record<string, string>>({});
  let busy = $state<string | null>(null);
  let errors = $state<Record<string, string | null>>({});

  const valueOf = (t: PrintText): string => typed[t.text_id] ?? t.text;
  const changed = (t: PrintText): boolean => valueOf(t) !== t.text;

  async function send(t: PrintText): Promise<void> {
    if (busy !== null || !changed(t)) return;
    busy = t.text_id;
    errors[t.text_id] = null;
    try {
      const refused = await save(t.text_id, valueOf(t));
      errors[t.text_id] = refused;
      if (refused === null) delete typed[t.text_id];
    } finally {
      busy = null;
    }
  }
</script>

{#if editable.length > 0}
  <section
    class="flex flex-col gap-3 rounded-card border border-line bg-surface-1 p-3"
    aria-label="Words on this page"
    data-testid="text-editor"
  >
    <h2 class="text-title font-semibold text-fg-1">Words on this page</h2>
    {#each editable as t (t.text_id)}
      <form
        class="flex flex-col gap-1"
        onsubmit={(e) => {
          e.preventDefault();
          void send(t);
        }}
      >
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">
            {TEXT_LABELS[t.role] ?? t.role}
          </span>
          <textarea
            class="input w-full touch:min-h-11"
            rows="2"
            maxlength={t.max_chars}
            value={valueOf(t)}
            oninput={(e) => (typed[t.text_id] = e.currentTarget.value)}
            disabled={busy === t.text_id}
            data-testid="text-field"></textarea>
        </label>
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="text-caption text-fg-3 tabular-nums" data-testid="text-count">
            {valueOf(t).length} of {t.max_chars}
          </span>
          <Button
            type="submit"
            size="sm"
            class="touch:min-h-11"
            loading={busy === t.text_id}
            disabled={!changed(t)}
            disabledReason="Change the text first"
            data-testid="text-save"
          >
            Save text
          </Button>
        </div>
        {#if errors[t.text_id]}
          <p class="text-body text-danger-text" role="alert" data-testid="text-error">
            {errors[t.text_id]}
          </p>
        {/if}
      </form>
    {/each}
  </section>
{/if}
