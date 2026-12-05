<script lang="ts">
  /**
   * A small tag (the xs control tier). Static by default; with `onclick` it is a button, and
   * `pressed` makes it a filter toggle (accent when on); with `href` (an app path, such as
   * `libraryHref` gives) it is a link to that page and ends in an arrow, so it reads as a link beside a static chip.
   * `onremove` adds a close button named
   * by `removeLabel`. Tones are the `.chip-*` classes in app.css; `suggested` is a dashed outline for something offered, not yet applied.
   */
  import type { Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  type Tone =
    | 'neutral'
    | 'accent'
    | 'success'
    | 'warn'
    | 'danger'
    | 'info'
    | 'holdout'
    | 'suggested';

  interface Props {
    tone?: Tone;
    icon?: IconName;
    pressed?: boolean;
    disabled?: boolean;
    title?: string;
    href?: string;
    onclick?: () => void;
    onremove?: () => void;
    removeLabel?: string;
    children: Snippet;
  }
  let {
    tone = 'neutral',
    icon,
    pressed,
    disabled,
    title,
    href,
    onclick,
    onremove,
    removeLabel = 'Remove',
    children,
  }: Props = $props();

  const effective = $derived(pressed ? 'accent' : tone);
  const cls = $derived(`chip ${effective === 'neutral' ? '' : `chip-${effective}`}`);
</script>

{#snippet content()}
  {#if icon}<Icon name={icon} size={12} />{/if}
  {@render children()}
{/snippet}

{#if href}
  <a class={cls} href={resolve(href as '/')} {title}>
    {@render content()}
    <span data-testid="chip-opens" class="inline-flex">
      <Icon name="chevron-right" size={12} />
    </span>
  </a>
{:else if onclick}
  <button type="button" class={cls} aria-pressed={pressed} {disabled} {title} {onclick}>
    {@render content()}
  </button>
{:else}
  <span class={cls} {title}>
    {@render content()}
    {#if onremove}
      <button
        type="button"
        class="touch-hit -my-1 -mr-1.5 grid size-6 place-items-center rounded-chip hover:text-fg-1"
        aria-label={removeLabel}
        title={removeLabel}
        onclick={onremove}
      >
        <Icon name="x" size={12} />
      </button>
    {/if}
  </span>
{/if}
