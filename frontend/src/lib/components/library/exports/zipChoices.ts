/**
 * What a zip may do with the place a photo was taken. The library's location policy (served by
 * `GET {prefix}/location_policy`) caps the choice: a library that stores positions as read
 * allows all three, one that stores them blurred allows blurring or removing, one that stores
 * none allows only removing. The server refuses a choice beyond the policy; this list only
 * keeps the dialog from offering one.
 */
import type { LocationPolicyView } from '$lib/api_libraryTidy';

export interface ZipChoice {
  value: 'keep' | 'coarse' | 'drop';
  label: string;
  help: string;
}

const CHOICES: readonly ZipChoice[] = [
  {
    value: 'keep',
    label: 'Keep the place',
    help: 'Each copy says where its photo was taken.',
  },
  {
    value: 'coarse',
    label: 'Blur the place',
    help: 'Positions in the copies are rounded to about 1 km, and place names below the city are removed.',
  },
  {
    value: 'drop',
    label: 'Remove the place',
    help: 'No position or place name is left in the copies.',
  },
];

const ALLOWED: Record<
  LocationPolicyView['location_policy'],
  readonly ZipChoice['value'][]
> = {
  store: ['keep', 'coarse', 'drop'],
  store_coarse: ['coarse', 'drop'],
  drop: ['drop'],
};

/** The choices a policy allows, most revealing first. */
export function allowedChoices(
  policy: LocationPolicyView['location_policy'],
): ZipChoice[] {
  const allowed = ALLOWED[policy];
  return CHOICES.filter((c) => allowed.includes(c.value));
}
