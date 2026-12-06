<script lang="ts">
  /**
   * The top bar's space switch: "Library | Workspace". A photo library is for browsing, people,
   * places and memories; a workspace is for labelling, review and training. The checked option is
   * the active project's served kind (`projectsStore.kind`), so nothing here is a second source of
   * truth. Choosing the other one goes where `planSpaceSwitch` says: the project of that kind used
   * last in this tab, the only one, the project switcher opened on that kind, or the create flow.
   *
   * It is the `Segmented` radio group, which follows the WAI-ARIA APG radio group pattern
   * (https://www.w3.org/WAI/ARIA/apg/patterns/radio/): the checked radio is the one tab stop,
   * Left/Right (Up/Down) move and check, Home and End jump. A radio group fits better than tabs
   * because there is no tab panel on the page: choosing a space navigates. `onnavigate` lets the
   * mobile drawer close once the choice is made.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Segmented from '$components/ui/Segmented.svelte';
  import {
    createProjectHref,
    planSpaceSwitch,
    spaceHomeHref,
  } from '$lib/projects/spaceSwitch';
  import type { ProjectKind } from '$lib/types';
  import { capabilitiesStore } from '$stores/capabilities.svelte';
  import { projectPickerRequest } from '$stores/projectPickerRequest.svelte';
  import { projectsStore } from '$stores/projects.svelte';

  interface Props {
    /** Called once the choice is decided, before navigating (the drawer closes). */
    onnavigate?: () => void;
    /** Writes the "Space" label beside the switch (the drawer has room for it). */
    showLabel?: boolean;
    /** Icons only, for the widths where the top bar has no room for the words; each radio is
     *  still named by its tooltip, which starts with the word. */
    compact?: boolean;
  }
  let { onnavigate, showLabel = false, compact = false }: Props = $props();

  const OPTIONS = [
    {
      value: 'library',
      label: 'Library',
      icon: 'library',
      title: 'Library: browse and search your photos, people, places and memories',
    },
    {
      value: 'workspace',
      label: 'Workspace',
      icon: 'workspace',
      title: 'Workspace: label images, review them and train a model',
    },
  ] as const;
  // A deployment without the workspace tiers leaves the Workspace option dead: it stays, shown
  // off, and its tooltip is the served sentence that says how to turn it on.
  const workspacesOff = $derived(capabilitiesStore.whyOff('workspaces'));
  const options = $derived(
    OPTIONS.map((o) => {
      const shown = compact ? { ...o, label: undefined } : o;
      return o.value === 'workspace' && workspacesOff
        ? { ...shown, disabled: true, title: workspacesOff }
        : shown;
    }),
  );

  let deciding = false;

  async function choose(value: string): Promise<void> {
    const kind = value as ProjectKind;
    if (kind === projectsStore.kind || deciding) return;
    deciding = true;
    try {
      const plan = await planSpaceSwitch(kind);
      onnavigate?.();
      if (plan.to === 'project')
        await goto(resolve(spaceHomeHref(kind, plan.slug) as '/'));
      else if (plan.to === 'create') await goto(resolve(createProjectHref(kind) as '/'));
      else projectPickerRequest.ask(kind);
    } finally {
      deciding = false;
    }
  }
</script>

<span data-testid="space-switch" class="shrink-0">
  <Segmented
    label="Space"
    {showLabel}
    size="sm"
    value={projectsStore.kind}
    {options}
    onchange={(v) => void choose(v)}
  />
</span>
