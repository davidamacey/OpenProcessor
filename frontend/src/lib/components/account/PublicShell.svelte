<script lang="ts">
  /**
   * The frame of the pages that open with nobody signed in (sign-in, setup): the app mark and
   * one narrow column. The title goes through `PageHeader`, as on every page.
   */
  import type { Snippet } from 'svelte';
  import AppLogo from '$components/AppLogo.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';

  interface Props {
    title: string;
    description?: string;
    children: Snippet;
  }
  let { title, description, children }: Props = $props();
  const appName =
    (import.meta.env?.PUBLIC_APP_NAME as string | undefined) || 'Cropwright';
  const appBadge = (import.meta.env?.PUBLIC_APP_BADGE as string | undefined) || 'CW';
</script>

<main
  class="mx-auto flex min-h-screen w-full max-w-md flex-col justify-start px-4 pt-[15vh] pb-8"
>
  <div class="mb-6 flex items-center gap-2 text-body font-semibold text-fg-1">
    <AppLogo class="h-8 w-8" label={appBadge} />
    {appName}
  </div>
  <PageHeader {title} {description} />
  {@render children()}
</main>
