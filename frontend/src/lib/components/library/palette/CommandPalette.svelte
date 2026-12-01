<script lang="ts">
  /**
   * The command palette: Ctrl+K or Cmd+K (or the Commands button) opens a list of every library
   * screen and every served rule preset; typing narrows it, the arrows move, Enter goes,
   * Escape closes and gives the focus back. The list is a combobox with a listbox, as the
   * WAI-ARIA Authoring Practices describe it: the input keeps the focus and
   * `aria-activedescendant` names the marked option. `?` shows the keyboard shortcuts (the
   * app's own sheet, `ShortcutOverlay`).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Kbd from '$components/ui/Kbd.svelte';
  import type { RulePreset } from '$contracts/ts/libraryWire';
  import { focusOnMount } from '$lib/actions/focusOnMount';
  import { apiErrorText } from '$lib/api_errors';
  import { getRulePresets } from '$lib/api_libraryBrowse';
  import { NAV_ENTRIES } from '$lib/library/navEntries';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { buildCommands, matchCommands, type Command } from './commands';

  let open = $state(false);
  let typed = $state('');
  let marked = $state(0);
  let presets = $state.raw<RulePreset[]>([]);
  let presetsError = $state<string | null>(null);
  let presetsRead = false;
  const listId = $props.id();

  const commands = $derived(buildCommands(NAV_ENTRIES, presets));
  const shown = $derived(matchCommands(commands, typed));
  const activeId = $derived(shown[marked] ? `${listId}-${marked}` : undefined);

  function show(): void {
    typed = '';
    marked = 0;
    open = true;
    if (presetsRead) return;
    presetsRead = true;
    getRulePresets().then(
      (got) => (presets = got.presets),
      (e) => {
        presetsRead = false;
        presetsError = apiErrorText(e);
      },
    );
  }

  function run(command: Command): void {
    open = false;
    if (command.href) void goto(resolve(command.href as '/'));
    else keyboardStore.toggleOverlay();
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const step = e.key === 'ArrowDown' ? 1 : -1;
      marked = shown.length === 0 ? 0 : (marked + step + shown.length) % shown.length;
    } else if (e.key === 'Enter' && shown[marked]) {
      e.preventDefault();
      run(shown[marked]);
    }
  }

  $effect(() => {
    const onwindow = (e: KeyboardEvent): void => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        show();
      }
    };
    window.addEventListener('keydown', onwindow);
    const offs = [
      ...['shift+?', '?'].map((combo) =>
        keyboardStore.register(
          combo,
          () => keyboardStore.toggleOverlay(),
          'global',
          'Show keyboard shortcuts',
        ),
      ),
      // Listed in the shortcut sheet only: the window listener above does the work, so the keys
      // also open the palette while a text box has the focus (the store skips those).
      ...['ctrl+k', 'meta+k'].map((combo) =>
        keyboardStore.register(combo, () => false, 'global', 'Open the command palette'),
      ),
    ];
    return () => {
      window.removeEventListener('keydown', onwindow);
      offs.forEach((off) => off());
    };
  });
  $effect(() => {
    void typed;
    marked = 0;
  });
  $effect(() => {
    document.getElementById(`${listId}-${marked}`)?.scrollIntoView({ block: 'nearest' });
  });
</script>

<!-- On a phone the button is a 44 px square beside the section select (one pinned row); from md it
     is the full-width "Commands" row above the sidebar. -->
<Button
  class="shrink-0 touch:min-h-11 max-md:min-h-11 max-md:min-w-11 max-md:justify-center max-md:px-0 md:mb-3 md:w-full md:justify-between"
  icon="command"
  aria-haspopup="dialog"
  data-testid="palette-open"
  onclick={show}
>
  <span class="max-md:sr-only">Commands</span>
  <Kbd combo="ctrl+k" class="text-caption max-md:hidden" />
</Button>

{#if open}
  <Modal
    label="Command palette"
    align="top"
    onclose={() => (open = false)}
    panelClass="w-full max-w-xl rounded-modal border border-line bg-surface-3 p-3 shadow-e3"
    data-testid="command-palette"
  >
    <input
      class="input mb-2 w-full touch:min-h-11"
      type="text"
      role="combobox"
      aria-label="Search commands"
      aria-expanded="true"
      aria-controls={listId}
      aria-autocomplete="list"
      aria-activedescendant={activeId}
      autocomplete="off"
      placeholder="Type a screen or a command"
      bind:value={typed}
      use:focusOnMount
      {onkeydown}
      data-testid="palette-input"
    />
    {#if shown.length === 0}
      <p class="px-2 py-3 text-body text-fg-2" data-testid="palette-empty">
        No command matches "{typed.trim()}"
      </p>
    {:else}
      <ul
        id={listId}
        role="listbox"
        aria-label="Commands"
        class="max-h-[60vh] overflow-y-auto"
      >
        {#each shown as command, i (command.id)}
          <li role="presentation">
            <button
              type="button"
              id="{listId}-{i}"
              role="option"
              aria-selected={i === marked}
              tabindex="-1"
              class="flex min-h-9 w-full items-center gap-3 rounded-control px-2 py-1.5 text-left text-body touch:min-h-11 {i ===
              marked
                ? 'bg-accent-soft text-accent-text'
                : 'text-fg-1 hover:bg-surface-2'}"
              onclick={() => run(command)}
              onpointermove={() => (marked = i)}
            >
              <Icon name={command.icon} size={16} class="shrink-0 text-fg-3" />
              <span class="min-w-0 flex-1 truncate" title={command.label}>
                {command.label}
              </span>
              {#if command.hint}
                <span class="max-w-48 truncate text-meta text-fg-2" title={command.hint}>
                  {command.hint}
                </span>
              {/if}
            </button>
          </li>
        {/each}
      </ul>
    {/if}
    {#if presetsError}
      <p
        class="mt-2 px-2 text-meta text-fg-2"
        role="status"
        data-testid="palette-presets-failed"
      >
        The presets did not load: {presetsError}
      </p>
    {/if}
  </Modal>
{/if}
