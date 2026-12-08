<script lang="ts">
  /**
   * The two things a calendar can do without asking: save an album for an entry with enough
   * photos, and accept a match that scores high enough. Both are off until the person turns
   * them on, and each says what will happen. Turning one on shows its limit; nothing is written
   * until the person saves a limit; the field starts at the limit the server serves as the default.
   * The limits are the server's to refuse.
   */
  import { tick } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import type { CalendarSource, CalendarSourceToggle } from '$contracts/ts/libraryWire';
  import SettingSwitch from './SettingSwitch.svelte';

  type Limits = Pick<
    CalendarSourceToggle,
    'auto_album_min_photos' | 'auto_accept_min_score'
  >;
  type Field = keyof Limits;

  interface Props {
    source: CalendarSource;
    busy: boolean;
    /** Writes the changed limit (a number turns it on, null turns it off); false when refused. */
    onsave: (change: Partial<Limits>) => Promise<boolean>;
    /** The trust offer was taken: show the accept limit so the person can set it. */
    wantScore?: boolean;
  }
  let { source, busy, onsave, wantScore = false }: Props = $props();

  const ROWS: {
    field: Field;
    label: string;
    help: string;
    limit: string;
    min: number;
    max?: number;
    step: number;
  }[] = [
    {
      field: 'auto_album_min_photos',
      label: 'Save albums for me',
      help: 'An entry with at least this many photos gets its album without asking. You can still delete it.',
      limit: 'Photos at least',
      min: 1,
      step: 1,
    },
    {
      field: 'auto_accept_min_score',
      label: 'Accept matches for me',
      help: 'A match that scores at least this is accepted without asking, and marked as accepted automatically.',
      limit: 'Score at least',
      min: 0.5,
      max: 1,
      step: 0.05,
    },
  ];

  let opened = $state<Record<Field, boolean>>({
    auto_album_min_photos: false,
    auto_accept_min_score: false,
  });
  let typed = $state<Record<Field, string | null>>({
    auto_album_min_photos: null,
    auto_accept_min_score: null,
  });
  let inputs = $state<Record<Field, HTMLInputElement | null>>({
    auto_album_min_photos: null,
    auto_accept_min_score: null,
  });

  const saved = (f: Field): number | null => source[f];
  const isOn = (f: Field): boolean => saved(f) !== null || opened[f];
  const text = (f: Field): string => typed[f] ?? String(saved(f) ?? '');
  const parsed = (row: (typeof ROWS)[number]): number | null => {
    const n = Number(text(row.field));
    if (text(row.field).trim() === '' || !Number.isFinite(n)) return null;
    if (n < row.min || (row.max !== undefined && n > row.max)) return null;
    return row.step === 1 && !Number.isInteger(n) ? null : n;
  };

  const DEFAULTS: Record<
    Field,
    'default_auto_album_min_photos' | 'default_auto_accept_min_score'
  > = {
    auto_album_min_photos: 'default_auto_album_min_photos',
    auto_accept_min_score: 'default_auto_accept_min_score',
  };

  async function open(f: Field): Promise<void> {
    opened[f] = true;
    if (typed[f] === null && saved(f) === null) typed[f] = String(source[DEFAULTS[f]]);
    await tick();
    inputs[f]?.focus();
  }

  $effect(() => {
    if (wantScore) void open('auto_accept_min_score');
  });

  async function toggle(f: Field, on: boolean): Promise<boolean> {
    if (on) {
      void open(f);
      return true;
    }
    opened[f] = false;
    typed[f] = null;
    if (saved(f) === null) return true;
    return onsave({ [f]: null });
  }

  async function save(row: (typeof ROWS)[number]): Promise<void> {
    const n = parsed(row);
    if (n === null) return;
    if (await onsave({ [row.field]: n })) {
      opened[row.field] = false;
      typed[row.field] = null;
    }
  }
</script>

<div class="flex flex-col" data-testid="source-switches">
  {#each ROWS as row (row.field)}
    <div data-testid="source-switch-{row.field}">
      <SettingSwitch
        label={row.label}
        help={row.help}
        checked={isOn(row.field)}
        disabled={busy}
        testid="switch-{row.field}"
        onchange={(on) => toggle(row.field, on)}
      />
      {#if isOn(row.field)}
        <div class="mb-2 ml-7 flex flex-wrap items-end gap-2">
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            {row.limit}
            <input
              type="number"
              class="input w-28"
              min={row.min}
              max={row.max}
              step={row.step}
              disabled={busy}
              value={text(row.field)}
              bind:this={inputs[row.field]}
              oninput={(e) => (typed[row.field] = e.currentTarget.value)}
              onkeydown={(e) => {
                if (e.key === 'Enter') void save(row);
              }}
              data-testid="limit-{row.field}"
            />
          </label>
          <Button
            size="sm"
            class="touch:min-h-11"
            disabled={busy || parsed(row) === null || parsed(row) === saved(row.field)}
            title={parsed(row) === null
              ? `Give a number from ${row.min}${row.max !== undefined ? ` to ${row.max}` : ''}`
              : undefined}
            data-testid="limit-save-{row.field}"
            onclick={() => void save(row)}
          >
            Save limit
          </Button>
        </div>
      {/if}
    </div>
  {/each}
</div>
