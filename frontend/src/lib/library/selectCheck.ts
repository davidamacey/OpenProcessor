/**
 * The round select check of a photo, face or person tile. The unselected circle sits on a dark
 * backing so its white ring keeps 3:1 against any picture, a light one included (WCAG 2.2,
 * 1.4.11); the selected one is the accent.
 */
export const checkClass = (selected: boolean): string =>
  selected ? 'rounded-full bg-accent' : 'rounded-full bg-black/50';

/** The check shows on hover, on focus inside the tile, and always where there is no hover. */
export const CHECK_SHOWN_ON_REACH =
  'opacity-0 focus-visible:opacity-100 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100';
