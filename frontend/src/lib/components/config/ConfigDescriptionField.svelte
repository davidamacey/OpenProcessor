<script lang="ts">
  /** The description box of a config editor: the viewed revision's, else the draft's. */
  interface Props {
    ed: {
      readonly viewing: { readonly description: string | null } | null;
      readonly editable: boolean;
      readonly draftDescription: string;
      setDescription(value: string): void;
    };
  }

  let { ed }: Props = $props();
  const text = $derived(
    ed.viewing ? (ed.viewing.description ?? '') : ed.draftDescription,
  );
</script>

<label class="flex flex-col gap-1 text-meta text-fg-2">
  Description
  <!-- A textarea that grows with its text, so a long description is read in full, not cut. -->
  <textarea
    class="input input-sm field-sizing-content max-w-md resize-none text-body"
    rows="1"
    value={text}
    readonly={!ed.editable}
    oninput={(e) => ed.setDescription((e.currentTarget as HTMLTextAreaElement).value)}
  ></textarea>
</label>
