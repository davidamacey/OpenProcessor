<script lang="ts">
  /**
   * The privacy settings of a project: whether plates are read (the modes the server offers, the
   * deployment ceiling and what is in effect), how long a stored reading is kept, and what faces
   * and plates look like on each surface: in the app, in a share and in an export (show, blur or
   * hide); the share and export columns are offered only while the server says this build covers
   * what leaves the account (`outbound_covers`). One save writes the whole row against the revision on screen; a refusal, a stale
   * revision included, shows the server's own sentence. Whether faces are found is the library's
   * own setting and is only shown here.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import SaveBar from '$components/ui/SaveBar.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import {
    createPrivacyController,
    type PrivacySubject,
    type PrivacySurface,
  } from '$lib/privacy/privacyController.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** Why the plate mode cannot be turned on here (the server's sentence); null when it can. */
    modeBlocked?: string | null;
    /** Turning plates off removes what is stored (a library): ask first. */
    removesOnOff?: boolean;
    /** The settings were written: the page around reads what it shows again. */
    onsaved?: () => void | Promise<void>;
  }
  let { modeBlocked = null, removesOnOff = false, onsaved }: Props = $props();

  const SUBJECTS: ReadonlyArray<{ id: PrivacySubject; label: string }> = [
    { id: 'faces', label: 'Faces' },
    { id: 'plates', label: 'Plates' },
  ];
  const ALL_SURFACES: ReadonlyArray<{ id: PrivacySurface; label: string }> = [
    { id: 'in_app', label: 'In the app' },
    { id: 'shares', label: 'Shares' },
    { id: 'exports', label: 'Exports' },
  ];
  /** The three display choices of the wire (`SurfaceActions`); the server serves no list of them. */
  const CHOICES = [
    { value: 'show', label: 'Show' },
    { value: 'blur', label: 'Blur' },
    { value: 'hide', label: 'Hide' },
  ];

  const privacy = createPrivacyController();
  let confirmingOff = $state(false);
  onMount(() => {
    void privacy.load();
    void words.ensure();
    return () => privacy.dispose();
  });

  const served = $derived(privacy.settings);
  const surfaces = $derived(
    ALL_SURFACES.filter((s) => s.id === 'in_app' || served?.outbound_covers),
  );
  // Whole class names, so Tailwind sees them.
  const columns = $derived(
    surfaces.length === ALL_SURFACES.length
      ? 'md:grid-cols-[6rem_repeat(3,minmax(0,1fr))]'
      : 'md:grid-cols-[6rem_minmax(0,1fr)]',
  );
  const modes = $derived(
    served
      ? served.modes_offered.map((m) => {
          const above =
            served.modes_offered.indexOf(m) >
            served.modes_offered.indexOf(served.ceiling);
          const blocked = m === 'raw' && served.plate_mode !== 'raw' && modeBlocked;
          return {
            value: m,
            label: words.mode(m).label,
            disabled: above || !!blocked,
            title: above
              ? `This installation allows at most: ${words.mode(served.ceiling).label}`
              : blocked || undefined,
          };
        })
      : [],
  );
  const turningOff = $derived(
    removesOnOff && served?.plate_mode !== 'off' && privacy.mode === 'off',
  );

  async function write(): Promise<void> {
    if (!(await privacy.save())) return;
    toastStore.success('The privacy settings are saved');
    await onsaved?.();
  }
  async function save(): Promise<void> {
    if (turningOff) confirmingOff = true;
    else await write();
  }
  async function confirmOff(): Promise<void> {
    await write();
    if (!privacy.saveError) confirmingOff = false;
  }
</script>

{#if privacy.error}
  <ErrorState
    title="The privacy settings did not load"
    message={privacy.error}
    onretry={() => void privacy.load()}
  />
{:else if words.error}
  <ErrorState
    title="The words did not load"
    message={words.error}
    onretry={() => void words.ensure()}
  />
{:else if !served || !words.ready}
  <div data-testid="privacy-loading"><Skeleton block class="h-40" /></div>
{:else}
  <div class="flex flex-col gap-6" data-testid="privacy-table">
    <div class="flex flex-col gap-3" data-testid="privacy-mode-block">
      <div data-testid="privacy-mode">
        <Segmented
          label="Plate text"
          showLabel
          options={modes}
          value={privacy.mode}
          onchange={(m) => (privacy.mode = m)}
        />
      </div>
      <p class="text-meta text-fg-2">{words.mode(privacy.mode).help}</p>
      <dl class="flex flex-col gap-2 text-body text-fg-2">
        <div class="flex flex-wrap items-center gap-2">
          <dt>In effect now</dt>
          <dd>
            <Chip tone={served.effective_mode === 'off' ? 'neutral' : 'accent'}>
              <span data-testid="privacy-effective">
                {words.mode(served.effective_mode).label}
              </span>
            </Chip>
          </dd>
        </div>
        <div class="flex flex-wrap items-center gap-2" data-testid="privacy-ceiling">
          <dt>This installation allows at most</dt>
          <dd><Chip>{words.mode(served.ceiling).label}</Chip></dd>
        </div>
        {#if served.faces_enabled !== null}
          <div
            class="flex flex-wrap items-center gap-2"
            data-testid="privacy-faces-state"
          >
            <dt>Finding faces</dt>
            <dd>
              <Chip tone={served.faces_enabled ? 'accent' : 'neutral'}>
                {served.faces_enabled ? 'On' : 'Off'}
              </Chip>
            </dd>
          </div>
        {/if}
      </dl>
      {#if privacy.mode === 'raw'}
        <label class="flex max-w-xs flex-col gap-1 text-meta text-fg-2">
          Keep stored text for (days)
          <input
            class="input tabular-nums"
            type="number"
            min="1"
            inputmode="numeric"
            data-testid="privacy-retention"
            bind:value={privacy.retention}
          />
          <span class="text-fg-3">Leave empty to keep it until it is removed.</span>
        </label>
      {/if}
    </div>

    <div
      role="table"
      aria-label="What faces and plates look like"
      class="flex flex-col gap-3"
    >
      <div role="row" class="hidden md:grid {columns} md:gap-3">
        <span role="columnheader" class="text-meta text-fg-3">Shown as</span>
        {#each surfaces as surface (surface.id)}
          <span role="columnheader" class="text-meta font-medium text-fg-2">
            {surface.label}
          </span>
        {/each}
      </div>
      {#each SUBJECTS as subject (subject.id)}
        <div
          role="row"
          class="grid gap-2 rounded-card border border-line p-3 {columns} md:items-center md:gap-3 md:border-0 md:p-0"
        >
          <span role="rowheader" class="text-body font-medium text-fg-1">
            {subject.label}
          </span>
          {#each surfaces as surface (surface.id)}
            <div
              role="cell"
              class="flex flex-wrap items-center gap-2"
              data-testid="privacy-{subject.id}-{surface.id}"
            >
              <span class="w-20 text-meta text-fg-3 md:hidden">{surface.label}</span>
              <Segmented
                label="{subject.label}, {surface.label}"
                size="sm"
                options={CHOICES}
                value={privacy.action(subject.id, surface.id)}
                onchange={(v) => privacy.setAction(subject.id, surface.id, v)}
              />
            </div>
          {/each}
        </div>
      {/each}
      <p class="text-meta text-fg-3" data-testid="privacy-outbound-note">
        Blur and Hide are drawn over your pictures in the app; the stored files are
        untouched.
        {served.outbound_covers
          ? 'A share or an export is made with the blur or cover in the picture.'
          : 'A share or an export is not blurred or covered in this version.'}
      </p>
    </div>

    {#if privacy.saveError}
      <div
        class="flex flex-wrap items-center gap-2"
        role="alert"
        data-testid="privacy-error"
      >
        <p class="text-body text-danger-text">{privacy.saveError}</p>
        {#if privacy.conflict}
          <Button size="sm" icon="refresh-cw" onclick={() => void privacy.load()}>
            Reload the settings
          </Button>
        {/if}
      </div>
    {/if}
  </div>
  <SaveBar
    dirty={privacy.dirty}
    saving={privacy.saving}
    onsave={() => void save()}
    ondiscard={() => privacy.discard()}
    message="The privacy settings have unsaved changes."
  />
{/if}

{#if confirmingOff}
  <ConfirmDialog
    title={words.control('turn_off').label}
    confirmLabel={words.control('turn_off').label}
    danger
    busy={privacy.saving}
    onconfirm={() => void confirmOff()}
    oncancel={() => (confirmingOff = false)}
  >
    <p class="text-body text-fg-1">{words.control('turn_off').help}</p>
    {#if privacy.saveError}
      <p class="mt-2 text-meta text-danger-text" role="alert">{privacy.saveError}</p>
    {/if}
  </ConfirmDialog>
{/if}
