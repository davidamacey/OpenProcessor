<!--
  One group as a gallery to compare: every member as a large tile with the served facts that decide
  a keep, its plain similarity to the main photo and the pair decisions. A decision applies at
  the next run; every served pin can be undone. A host that can resolve the group (the library's
  Duplicates screen) passes `keep`: the tiles then carry a radio, the served best photo is marked,
  and one button keeps the chosen photo and moves the others to the trash after a confirm with the
  served count. The tile size follows `--tile-size` of any ancestor. In a library (`compare`), "Compare" opens the first four of them side by side in the compare view; the keep
  flow is untouched.
-->
<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { resolve } from '$app/paths';
  import { projectHref } from '$lib/projectPaths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import CompareView from '$components/library/compare/CompareView.svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import NearDupMemberTile from '$lib/components/nearDup/NearDupMemberTile.svelte';
  import { createDuplicateKeepController } from '$lib/nearDup/duplicateKeepController.svelte';
  import { createNearDupGroupController } from '$lib/nearDup/nearDupGroupController.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { plural } from '$lib/format/plural';
  import type { NearDupGroupSummary } from '$contracts/ts/curationWire';
  import type { NearDupLevel } from '$lib/nearDup/wireTypes';

  const GALLERY_COLUMNS =
    'repeat(auto-fill, minmax(min(100%, var(--tile-size, 14rem)), 1fr))';

  let {
    level,
    group,
    onclose,
    ondecided,
    keep,
    compare = false,
  }: {
    level: NearDupLevel;
    /** The facts the title needs; a summary from the group list or an image's `near_dup`. */
    group: Pick<NearDupGroupSummary, 'group_id' | 'purpose'> & { size: number | null };
    onclose: () => void;
    /** A decision was made or undone: the status gains pending rows. */
    ondecided?: () => void;
    /** Present where the group can be resolved (the library's Duplicates screen): the photos
     *  chosen to keep go to the trash. `onkept` runs after the write and after its Undo. */
    keep?: { onkept: () => void };
    /** Offer "Compare": only a library holds the compare route. */
    compare?: boolean;
  } = $props();

  // The modal is mounted per group (`{#key}` in the page), so level and group are fixed here.
  // svelte-ignore state_referenced_locally
  const ctl = createNearDupGroupController(level, group.group_id);
  // svelte-ignore state_referenced_locally
  const resolver = keep
    ? createDuplicateKeepController(group.group_id, keep.onkept)
    : null;
  // svelte-ignore state_referenced_locally
  const radioName = `keep-${group.group_id}`;

  onMount(() => {
    void ctl.load();
    void resolver?.load();
    return () => {
      ctl.dispose();
      resolver?.dispose();
    };
  });

  let keepBar = $state<HTMLElement>();
  let comparing = $state<string[] | null>(null);

  /** The question is a dialog over this one; the keep button was disabled while it was read, so
   *  it never held focus for the dialog to hand back. */
  async function cancelAsking(): Promise<void> {
    resolver?.cancel();
    await tick();
    keepBar?.querySelector<HTMLElement>('[data-testid="near-dup-keep"]')?.focus();
  }

  const rep = $derived(ctl.detail?.members.find((m) => m.is_representative) ?? null);
  const members = $derived(ctl.detail?.members ?? []);
  /** The title counts the cards below it once they are loaded, so it never promises more than it shows. */
  const memberCount = $derived(members.length > 0 ? members.length : group.size);
  const MOST_COMPARED = 4;
  const comparable = $derived(
    members.flatMap((m) => (m.image_id ? [m.image_id] : [])).slice(0, MOST_COMPARED),
  );
  const kind = $derived(group.purpose === 'dedup' ? 'Duplicate group' : 'Leak group');

  async function decide(memberId: string, kind: 'same' | 'different'): Promise<void> {
    if (!rep) return;
    await ctl.decide(rep.member_id, memberId, kind);
    ondecided?.();
  }

  async function undo(id: string): Promise<void> {
    await ctl.undo(id);
    ondecided?.();
  }

  /** The photo's own page: the library viewer, whose Back returns to this group. */
  const openPath = (imageId: string | null): string | undefined =>
    keep && imageId
      ? libraryHref(`/library/photo/${encodeURIComponent(imageId)}`)
      : undefined;
</script>

<Modal
  label="Near-duplicate group"
  {onclose}
  panelClass="w-full max-w-6xl max-h-[92vh] overflow-y-auto rounded-lg border border-line bg-surface-0 p-4 shadow-2xl md:p-5"
  data-testid="near-dup-group-modal"
>
  <header class="mb-3 flex flex-wrap items-baseline gap-x-3 gap-y-2">
    <h2 class="text-title font-semibold">
      {kind}{memberCount == null ? '' : `, ${plural(memberCount, 'photo')}`}
    </h2>
    <span class="grow"></span>
    <a
      class="btn-sm"
      data-testid="near-dup-open-workspace"
      href={resolve(
        projectHref(
          `/workspace?view=gallery&scope=${encodeURIComponent(`near_dup:${group.group_id}`)}`,
        ),
      )}
    >
      Open in workspace
    </a>
    {#if compare && comparable.length >= 2}
      <Button
        size="sm"
        icon="compare"
        title="Compare the first four photos side by side"
        data-testid="near-dup-compare"
        onclick={() => (comparing = comparable)}
      >
        Compare
      </Button>
    {/if}
    <button type="button" class="btn-sm" onclick={onclose}>Close</button>
  </header>

  {#if ctl.loading}
    <p class="text-body text-fg-3">Loading the group…</p>
  {:else if ctl.error}
    <p class="text-body text-danger-text" role="alert" data-testid="near-dup-group-error">
      {ctl.error}
    </p>
  {:else if ctl.detail}
    <p class="mb-3 text-meta text-fg-2">
      {#if keep}
        Compare the photos and choose the one to keep.
      {/if}
      A decision applies from the next run. "Not a duplicate" pins a photo apart from the main
      photo; "Keep together" pins it to the main photo.
    </p>
    {#if ctl.actionError}
      <p
        class="mb-2 text-meta text-danger-text"
        role="alert"
        data-testid="near-dup-action-error"
      >
        {ctl.actionError}
      </p>
    {/if}
    {#if resolver?.loadError}
      <p
        class="mb-2 text-meta text-danger-text"
        role="alert"
        data-testid="near-dup-keep-error"
      >
        {resolver.loadError}
      </p>
    {/if}
    {#if resolver && resolver.choice !== null}
      <div
        class="mb-3 flex flex-wrap items-center gap-3"
        bind:this={keepBar}
        data-testid="near-dup-keep-bar"
      >
        <Button
          variant="danger"
          icon="trash"
          loading={resolver.busy}
          disabled={members.length < 2}
          data-testid="near-dup-keep"
          onclick={() => void resolver.ask()}
        >
          Keep this, move the other {plural(members.length - 1, 'photo')} to trash
        </Button>
        {#if resolver.askError}
          <span
            class="text-meta text-danger-text"
            role="alert"
            data-testid="near-dup-keep-refused"
          >
            {resolver.askError}
          </span>
        {/if}
      </div>
    {/if}
    <ul
      class="grid gap-3"
      style:grid-template-columns={GALLERY_COLUMNS}
      data-testid="near-dup-members"
    >
      {#each members as m (m.member_id)}
        <NearDupMemberTile
          member={m}
          label={`${level} ${m.member_id}`}
          suggested={resolver !== null &&
            m.image_id !== null &&
            m.image_id === resolver.suggestedId}
          reasons={m.image_id ? (resolver?.reasonsOf(m.image_id) ?? []) : []}
          openHref={openPath(m.image_id)}
          keep={resolver && m.image_id
            ? {
                name: radioName,
                chosen: resolver.choice === m.image_id,
                onchoose: () => resolver.choose(m.image_id!),
              }
            : undefined}
          busy={ctl.busy}
          ondecide={(k) => void decide(m.member_id, k)}
          onundo={(id) => void undo(id)}
        />
      {/each}
    </ul>
    {#if ctl.pinned > 0}
      <p class="mt-3 text-meta text-warn-text" data-testid="near-dup-decided-note">
        {ctl.pinned} decision{ctl.pinned === 1 ? '' : 's'} saved; run the level again to apply
        {ctl.pinned === 1 ? 'it' : 'them'}.
      </p>
    {/if}
  {/if}
</Modal>

{#if resolver?.asking}
  <ConfirmDialog
    title="Move {plural(resolver.asking.count, 'photo')} to the trash?"
    confirmLabel="Keep this, move to trash"
    danger
    busy={resolver.busy}
    onconfirm={() => void resolver.confirm()}
    oncancel={() => void cancelAsking()}
  >
    <p class="text-body text-fg-1" data-testid="near-dup-keep-confirm">
      The photo you chose stays in the library. The other
      {plural(resolver.asking.count, 'photo')} wait in the trash, where you can restore them.
      No file in your source folder is touched.
    </p>
  </ConfirmDialog>
{/if}

{#if comparing}
  <CompareView
    imageIds={comparing}
    notes={resolver
      ? Object.fromEntries(comparing.map((id) => [id, resolver.reasonsOf(id)]))
      : undefined}
    onclose={() => (comparing = null)}
  />
{/if}
