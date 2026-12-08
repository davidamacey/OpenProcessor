import { formatDay, formatMonthDay } from '$lib/format/date';
import { plural } from '$lib/format/plural';
import type { BirthDate } from '$contracts/ts/libraryWire';

const two = (n: number): string => String(n).padStart(2, '0');

/** "Mar 12, 2020, 3 years old" or "March 12": the served date in the person's locale and the
 *  served age. */
export function birthText(
  birth: BirthDate,
  ageYears: number | null | undefined,
  locale?: string,
): string {
  const date =
    birth.year === null
      ? formatMonthDay(birth.month, birth.day, locale)
      : formatDay(
          `${String(birth.year).padStart(4, '0')}-${two(birth.month)}-${two(birth.day)}`,
          locale,
        );
  return ageYears == null ? date : `${date}, ${plural(ageYears, 'year')} old`;
}

/** The button that opens the birth date dialog: the date has no verb of its own, so a word says
 *  what it is. */
export function birthButtonLabel(
  birth: BirthDate,
  ageYears: number | null | undefined,
  locale?: string,
): string {
  return `Born ${birthText(birth, ageYears, locale)}`;
}
