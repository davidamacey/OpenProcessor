<script lang="ts">
  /**
   * The one button. It renders the control-tier classes in app.css (`.btn`, `.btn-sm`,
   * `.btn-primary`, ...), so the 390 hand-written `class="btn"` sites and this component are
   * the same styling, not two copies. One `primary` per view. `loading` disables the button,
   * sets aria-busy and swaps the leading icon for a spinner. An icon-only button needs an
   * `aria-label`, and shows it as its tooltip unless a `title` is given.
   *
   * `disabledReason` says why a disabled button is disabled. A natively disabled button shows
   * no tooltip in every browser and cannot be focused, so with a reason the button is
   * `aria-disabled` instead (still focusable and hoverable), the press does nothing, and the
   * reason is its tooltip and its accessible description. A finger has no hover, so pressing
   * the button also shows the reason as a toast (UX rule 3.5). The reason is never drawn
   * beside the button: a caption would be a sibling in the parent's layout and could break it.
   */
  import type { Snippet } from 'svelte';
  import type { HTMLButtonAttributes } from 'svelte/elements';
  import { toastStore } from '$stores/toast.svelte';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  interface Props extends Omit<HTMLButtonAttributes, 'children' | 'class'> {
    variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
    size?: 'sm' | 'md';
    loading?: boolean;
    /** A leading icon, or the only content when there are no children. */
    icon?: IconName;
    /** Why the button is disabled, in words a person understands; used only while it is. */
    disabledReason?: string;
    class?: string;
    children?: Snippet;
  }
  let {
    variant = 'secondary',
    size = 'md',
    loading = false,
    icon,
    disabledReason,
    class: className = '',
    type = 'button',
    disabled,
    title,
    onclick,
    children,
    ...rest
  }: Props = $props();
  const reasonId = $props.id();

  const VARIANT = {
    primary: 'btn-primary',
    secondary: '',
    ghost: 'btn-ghost',
    danger: 'btn-danger',
  } as const;
  const iconOnly = $derived(!!icon && !children);
  // A busy button is natively disabled: its reason is "working", which its spinner shows.
  const explained = $derived(!!disabled && !loading && !!disabledReason);
  const tooltip = $derived(
    explained ? disabledReason : (title ?? (iconOnly ? rest['aria-label'] : undefined)),
  );
  let shownToast = '';
  function press(e: MouseEvent & { currentTarget: EventTarget & HTMLButtonElement }) {
    if (explained) {
      e.preventDefault();
      if (shownToast) toastStore.dismiss(shownToast);
      shownToast = toastStore.info(disabledReason!);
      return;
    }
    onclick?.(e);
  }
</script>

<button
  {...rest}
  {type}
  title={tooltip}
  disabled={(disabled && !explained) || loading}
  aria-disabled={explained || undefined}
  aria-describedby={explained ? reasonId : undefined}
  aria-busy={loading || undefined}
  onclick={press}
  class="{size === 'sm' ? 'btn-sm' : 'btn'} {VARIANT[variant]} {iconOnly
    ? 'btn-icon shrink-0'
    : ''} {className}"
>
  {#if loading}
    <Icon name="loader-circle" size={size === 'sm' ? 14 : 16} class="animate-spin" />
  {:else if icon}
    <Icon name={icon} size={size === 'sm' ? 14 : 16} />
  {/if}
  {@render children?.()}
</button>{#if explained}<span id={reasonId} class="btn-reason">
    {disabledReason}
  </span>{/if}
