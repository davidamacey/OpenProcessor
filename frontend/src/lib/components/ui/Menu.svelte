<script lang="ts">
  /**
   * A button that opens a list of actions or links (`Popover` underneath). Items are either
   * links (`href`, an app path built with `projectHref`) or actions (`onselect`); arrow keys
   * move between them, Home and End jump, Escape closes, and so does moving focus to another
   * control (the APG menu button pattern: https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/).
   * `current` marks the active link. Consecutive items with the same `group` form one named group
   * (`role="group"`), and a separator sits between groups (the APG menu with groups example). An item's `hint` is one line under its label that says what
   * it does; the item's name stays the label and the hint is its description.
   */
  import { resolve } from '$app/paths';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';
  import Popover from './Popover.svelte';

  export interface MenuItem {
    id: string;
    label: string;
    href?: string;
    onselect?: () => void;
    icon?: IconName;
    /** The name of the group the item belongs to; groups are drawn in the order they appear. */
    group?: string;
    /** One line under the label saying what the item does, for two items that read alike. */
    hint?: string;
    tone?: 'danger';
    disabled?: boolean;
    testid?: string;
  }
  interface Props {
    label: string;
    items: MenuItem[];
    current?: string;
    align?: 'start' | 'end';
    triggerClass?: string;
    triggerTestid?: string;
    /** An icon instead of the visible label (the label stays the button's accessible name). */
    triggerIcon?: IconName;
    /** The button is off; `disabledReason` is its tooltip, saying why. */
    disabled?: boolean;
    disabledReason?: string;
  }
  let {
    label,
    items,
    current,
    align = 'start',
    triggerClass = 'btn-sm btn-ghost',
    triggerTestid,
    triggerIcon,
    disabled = false,
    disabledReason,
  }: Props = $props();

  const uid = $props.id();
  let open = $state(false);
  let list = $state<HTMLDivElement | null>(null);
  let triggerEl = $state<HTMLButtonElement | null>(null);

  const ITEM =
    'flex w-full items-center gap-2 px-3 py-1.5 touch:min-h-11 text-left text-body hover:bg-surface-2 focus-visible:bg-surface-2';
  const toneClass = (item: MenuItem): string =>
    item.tone === 'danger' ? 'text-danger-text' : 'text-fg-1';

  // With a hint the name is the label alone and the hint is the description, so a screen reader
  // does not read the whole line as the item's name.
  const describe = (item: MenuItem): Record<string, string> =>
    item.hint
      ? {
          'aria-labelledby': `${uid}-${item.id}-label`,
          'aria-describedby': `${uid}-${item.id}-hint`,
        }
      : {};

  // Runs of consecutive items with one `group`; an item with none is a run of its own.
  const runs = $derived(
    items.reduce<{ group?: string; items: MenuItem[] }[]>((out, item) => {
      const last = out[out.length - 1];
      if (last && item.group !== undefined && last.group === item.group) {
        last.items.push(item);
      } else out.push({ group: item.group, items: [item] });
      return out;
    }, []),
  );

  function choose(item: MenuItem): void {
    open = false;
    item.onselect?.();
  }

  function onListKeydown(e: KeyboardEvent): void {
    const els = Array.from(
      list?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled])') ?? [],
    );
    if (!els.length) return;
    const at = els.indexOf(document.activeElement as HTMLElement);
    let next = -1;
    if (e.key === 'ArrowDown') next = (at + 1) % els.length;
    else if (e.key === 'ArrowUp') next = (at - 1 + els.length) % els.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = els.length - 1;
    if (next < 0) return;
    e.preventDefault();
    els[next]!.focus();
  }

  // Focus that moves to another control closes the menu; one that moves between its items or
  // back to its trigger does not (a press on the trigger moves focus there before its click, and
  // closing here would let that click open the menu again). A null target is a window blur or a
  // press on plain page, which the popover's pointer rule already handles.
  function onListFocusout(e: FocusEvent): void {
    const to = e.relatedTarget as Node | null;
    if (to && !list?.contains(to) && to !== triggerEl) open = false;
  }

  function focusFirst(node: HTMLElement): void {
    queueMicrotask(() =>
      node.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')?.focus(),
    );
  }
</script>

{#snippet body(item: MenuItem)}
  {#if item.icon}<Icon
      name={item.icon}
      size={14}
      class={item.hint ? 'self-start mt-1' : ''}
    />{/if}
  {#if item.hint}
    <span class="flex flex-col">
      <span id="{uid}-{item.id}-label">{item.label}</span>
      <span id="{uid}-{item.id}-hint" class="text-meta font-normal text-fg-2">
        {item.hint}
      </span>
    </span>
  {:else}
    {item.label}
  {/if}
{/snippet}

<Popover {label} {align} bind:open panelClass="min-w-48 py-1">
  {#snippet trigger({ open: isOpen, attrs })}
    <button
      type="button"
      class={triggerClass}
      data-testid={triggerTestid}
      bind:this={triggerEl}
      {disabled}
      title={disabled ? disabledReason : triggerIcon ? label : undefined}
      aria-label={triggerIcon ? label : undefined}
      {...attrs}
    >
      {#if triggerIcon}
        <Icon name={triggerIcon} size={14} />
      {:else}
        {label}
        <Icon name={isOpen ? 'chevron-up' : 'chevron-down'} size={14} />
      {/if}
    </button>
  {/snippet}
  <div
    role="menu"
    tabindex="-1"
    aria-label={label}
    bind:this={list}
    onkeydown={onListKeydown}
    onfocusout={onListFocusout}
    use:focusFirst
  >
    {#each runs as run, r (r)}
      {#if r > 0}<div class="my-1 border-t border-line" role="separator"></div>{/if}
      <div role={run.group ? 'group' : 'none'} aria-label={run.group}>
        {#each run.items as item (item.id)}
          {#if item.href}
            <a
              role="menuitem"
              class="{ITEM} {toneClass(item)} {current === item.id ? 'font-medium' : ''}"
              href={resolve(item.href as '/')}
              aria-current={current === item.id ? 'page' : undefined}
              data-testid={item.testid}
              {...describe(item)}
              onclick={() => choose(item)}
            >
              {@render body(item)}
            </a>
          {:else}
            <button
              type="button"
              role="menuitem"
              class="{ITEM} {toneClass(item)} disabled:opacity-50"
              disabled={item.disabled}
              data-testid={item.testid}
              {...describe(item)}
              onclick={() => choose(item)}
            >
              {@render body(item)}
            </button>
          {/if}
        {/each}
      </div>
    {/each}
  </div>
</Popover>
