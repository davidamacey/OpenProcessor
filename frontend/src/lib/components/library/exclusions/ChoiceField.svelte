<script lang="ts">
  /**
   * One labelled choice read from a served list: loading shows a bar of the field's size, a
   * failed read says why and offers a retry, an empty list says why it is empty (`empty`), and
   * a list is a native select. The list is read once when the field appears.
   */
  import type { Snippet } from 'svelte';
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import type { Option } from '$lib/components/library/exclusions/subjectOptions';

  interface Props {
    label: string;
    help?: string;
    value: string;
    onchange: (value: string) => void;
    load: () => Promise<Option[]>;
    /** What the select says before a choice is made. */
    placeholder: string;
    testid: string;
    /** Shown instead of the select when the list is empty: why, and what to do. */
    empty?: Snippet;
  }
  let { label, help, value, onchange, load, placeholder, testid, empty }: Props =
    $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let options = $state<Option[]>([]);
  let reason = $state('');

  async function read(): Promise<void> {
    status = 'loading';
    try {
      options = await load();
      status = 'ready';
    } catch (e) {
      reason = apiErrorText(e);
      status = 'failed';
    }
  }
  onMount(() => void read());
</script>

<div class="block text-body">
  <label for="choice-{testid}" class="mb-1 block text-meta text-fg-2">{label}</label>
  {#if status === 'loading'}
    <div class="h-8 w-full max-md:h-11" data-testid="{testid}-loading">
      <Skeleton block />
    </div>
  {:else if status === 'failed'}
    <p class="mb-1 text-danger-text" role="alert" data-testid="{testid}-error">
      {reason}
    </p>
    <Button size="sm" icon="refresh-cw" onclick={() => void read()}>Try again</Button>
  {:else if options.length === 0 && empty}
    <div class="text-fg-2" data-testid="{testid}-empty">{@render empty()}</div>
  {:else}
    <select
      id="choice-{testid}"
      class="select w-full max-md:min-h-11"
      {value}
      onchange={(e) => onchange(e.currentTarget.value)}
      data-testid={testid}
    >
      <option value="" disabled>{placeholder}</option>
      {#each options as o (o.value)}
        <option value={o.value}>{o.label}</option>
      {/each}
    </select>
  {/if}
  {#if help && status === 'ready'}
    <span class="mt-1 block text-caption text-fg-3">{help}</span>
  {/if}
</div>
