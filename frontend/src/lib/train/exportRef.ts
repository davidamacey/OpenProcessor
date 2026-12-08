/** An export is named by its profile (`null` for the multi-class export) and its version folder. */
import type { ExportDataset, ExportRef } from '$lib/types_export';

export function refOfDataset(d: ExportDataset): ExportRef {
  return { profile_name: d.profile_name ?? null, export_name: d.export_name };
}

/** `profile/name` or `name`: the picker's option value and the label shown for an export. */
export function refKey(ref: ExportRef | null): string {
  if (!ref) return '';
  return ref.profile_name ? `${ref.profile_name}/${ref.export_name}` : ref.export_name;
}
