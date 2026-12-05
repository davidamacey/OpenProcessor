<script lang="ts">
  /**
   * The licence, the copyright line and the links a person is owed: the full licence text, the
   * source code (AGPL-3.0 section 13: a person who uses the program over a network is offered
   * its source), the documentation and the third-party notices. Everything comes from `GET /about`
   * through the shared `aboutStore`; nothing shows until the facts are loaded.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { textUrl } from '$lib/api_about';
  import { aboutStore } from '$stores/about.svelte';
  import { untrack } from 'svelte';

  interface Props {
    class?: string;
  }
  let { class: className = 'mb-4' }: Props = $props();

  const info = $derived(aboutStore.info);

  $effect(() => {
    untrack(() => void aboutStore.ensure());
  });

  const LINK =
    'inline-flex min-h-6 touch:min-h-11 items-center gap-1 text-accent-text hover:underline';
</script>

{#if info}
  <div class={className} data-testid="about-legal">
    <p class="text-meta text-fg-2">
      Licensed under the {info.license_name} ({info.license_id}).
    </p>
    <p class="mb-2 text-meta text-fg-3" data-testid="about-copyright">{info.copyright}</p>
    <ul class="flex flex-wrap gap-x-4 gap-y-1 text-meta">
      <!-- eslint-disable svelte/no-navigation-without-resolve -- served texts and external sites, not SvelteKit routes -->
      <li>
        <a
          class={LINK}
          href={textUrl(info.license_path)}
          target="_blank"
          rel="noopener"
          data-testid="about-license"
        >
          License text <Icon name="external-link" size={12} />
        </a>
      </li>
      <li>
        <a
          class={LINK}
          href={info.source_url}
          target="_blank"
          rel="noopener noreferrer"
          data-testid="about-source"
        >
          Source code <Icon name="external-link" size={12} />
        </a>
      </li>
      <li>
        <a
          class={LINK}
          href={info.docs_url}
          target="_blank"
          rel="noopener noreferrer"
          data-testid="about-docs"
        >
          Documentation <Icon name="external-link" size={12} />
        </a>
      </li>
      <li>
        <a
          class={LINK}
          href={textUrl(info.notices_path)}
          target="_blank"
          rel="noopener"
          data-testid="about-notices"
        >
          Third-party notices <Icon name="external-link" size={12} />
        </a>
      </li>
      <!-- eslint-enable svelte/no-navigation-without-resolve -->
    </ul>
  </div>
{/if}
