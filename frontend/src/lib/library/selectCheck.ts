/**
 * The round select check of a photo, face or person tile. The unselected circle sits on a dark
 * backing so its white ring keeps 3:1 against any picture, a light one included (WCAG 2.2,
 * 1.4.11); the selected one is the accent.
 */
export const checkClass = (selected: boolean): string =>
  selected ? 'rounded-full bg-accent' : 'rounded-full bg-black/50';

/** The check of a photo or person shows on hover and on focus inside the tile, and on every
 *  tile while something is selected; never on a touch screen at rest. A touch screen starts a
 *  selection with a long press (`$lib/actions/longPress`). */
export const CHECK_SHOWN_ON_HOVER =
  'opacity-0 focus-visible:opacity-100 group-hover:opacity-100 group-focus-within:opacity-100';

/** A secondary act of a tile (the open-photo icon of a face) shows on hover and focus, and
 *  always where there is no hover to find it with. */
export const CHECK_SHOWN_ON_REACH = `${CHECK_SHOWN_ON_HOVER} [@media(hover:none)]:opacity-100`;
