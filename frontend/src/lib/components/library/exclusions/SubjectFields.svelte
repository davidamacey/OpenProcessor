<script lang="ts">
  /**
   * The fields that name what a rule covers, for the kind chosen in the form: a person, an
   * object class, a phrase, two dates, a date or holiday of every year, a country or an album.
   * The pickers read their lists from the server (`subjectOptions`); the holiday picker lists
   * the holidays of the library's country.
   */
  import { resolve } from '$app/paths';
  import Segmented from '$components/ui/Segmented.svelte';
  import ChoiceField from '$lib/components/library/exclusions/ChoiceField.svelte';
  import type { Draft } from '$lib/components/library/exclusions/ruleDraft';
  import {
    albumOptions,
    classOptions,
    countryOptions,
    holidayOptions,
    personOptions,
  } from '$lib/components/library/exclusions/subjectOptions';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    draft: Draft;
  }
  let { draft = $bindable() }: Props = $props();

  // A pre-filled subject is read once, when the form opens: the pickers always list it.
  const opened = {
    person: draft.personId,
    className: draft.className,
    holiday: draft.holiday,
  };
</script>

{#if draft.kind === 'person'}
  <ChoiceField
    label="Person"
    help="Named people only. To exclude someone who has no name yet, use Exclude in the menu on their page."
    value={draft.personId}
    onchange={(v) => (draft.personId = v)}
    load={() => personOptions(opened.person)}
    placeholder="Choose a person"
    testid="subject-person"
  />
  <p class="text-meta text-fg-3" data-testid="person-limit-note">
    Photos where the person's face is not visible may still appear. Review candidates to
    catch more.
  </p>
{:else if draft.kind === 'class'}
  <ChoiceField
    label="Object"
    help="Photos where this kind of object was found."
    value={draft.className}
    onchange={(v) => (draft.className = v)}
    load={() => classOptions(opened.className)}
    placeholder="Choose an object"
    testid="subject-class"
  />
{:else if draft.kind === 'text'}
  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Text</span>
    <input
      type="text"
      class="input w-full touch:min-h-11"
      bind:value={draft.text}
      maxlength="200"
      autocomplete="off"
      data-testid="subject-text"
    />
    <span class="mt-1 block text-caption text-fg-3">
      Photos where this text was read in the picture.
    </span>
  </label>
{:else if draft.kind === 'date_range'}
  <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">First day</span>
      <input
        type="date"
        class="input w-full touch:min-h-11"
        bind:value={draft.from}
        data-testid="subject-from"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Last day</span>
      <input
        type="date"
        class="input w-full touch:min-h-11"
        bind:value={draft.to}
        data-testid="subject-to"
      />
    </label>
  </div>
  <p class="text-caption text-fg-3">Both days are included.</p>
{:else if draft.kind === 'annual_date'}
  <Segmented
    label="Kind of date"
    value={draft.mode}
    options={[
      { value: 'date', label: 'A date' },
      { value: 'holiday', label: 'A holiday' },
    ]}
    onchange={(v) => (draft.mode = v === 'holiday' ? 'holiday' : 'date')}
  />
  {#if draft.mode === 'holiday'}
    <ChoiceField
      label="Holiday"
      help="The holidays of your library's country, every year."
      value={draft.holiday}
      onchange={(v) => (draft.holiday = v)}
      load={() => holidayOptions(opened.holiday)}
      placeholder="Choose a holiday"
      testid="subject-holiday"
    >
      {#snippet empty()}
        <p>
          No holidays are listed because no holiday country is set. Choose one in the
          <a
            class="text-accent-text hover:underline"
            href={resolve(libraryHref('/library/settings') as '/')}
          >
            library settings
          </a>.
        </p>
      {/snippet}
    </ChoiceField>
  {:else}
    <div class="grid grid-cols-3 gap-3">
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Month</span>
        <select
          class="select w-full touch:min-h-11"
          bind:value={draft.month}
          data-testid="subject-month"
        >
          <option value="" disabled>Month</option>
          {#each Array.from({ length: 12 }, (_, i) => i + 1) as m (m)}
            <option value={String(m)}>
              {new Date(2000, m - 1, 1).toLocaleString(undefined, {
                month: 'long',
              })}
            </option>
          {/each}
        </select>
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Day</span>
        <input
          type="number"
          min="1"
          max="31"
          class="input w-full touch:min-h-11"
          value={draft.day}
          oninput={(e) => (draft.day = e.currentTarget.value)}
          data-testid="subject-day"
        />
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Days after</span>
        <input
          type="number"
          min="0"
          max="30"
          class="input w-full touch:min-h-11"
          value={draft.span}
          oninput={(e) => (draft.span = e.currentTarget.value)}
          data-testid="subject-span"
        />
      </label>
    </div>
    <p class="text-caption text-fg-3">
      Days after counts the days after this date that the rule also covers; 0 is that day
      only.
    </p>
  {/if}
{:else if draft.kind === 'place'}
  <ChoiceField
    label="Country"
    help="Photos taken in this country."
    value={draft.countryCode}
    onchange={(v) => (draft.countryCode = v)}
    load={countryOptions}
    placeholder="Choose a country"
    testid="subject-place"
  />
{:else}
  <ChoiceField
    label="Album"
    help="Photos in this album."
    value={draft.albumId}
    onchange={(v) => (draft.albumId = v)}
    load={albumOptions}
    placeholder="Choose an album"
    testid="subject-album"
  />
{/if}
