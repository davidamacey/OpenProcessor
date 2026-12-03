/**
 * The address of a share link, and what the page does with it. The key of an opaque link lives
 * in the address fragment (`/s/#<key>`): a fragment is never sent in a request or a Referer
 * header, so no server log holds it. The page reads it once, posts it in a body, and replaces
 * the address with `/s/l/<link_id>`; the visit then resumes through the per-link cookie.
 */

/** The visit's own address once the link is open; it carries no key. */
export function visitPath(linkId: string): string {
  return `/s/l/${encodeURIComponent(linkId)}`;
}

/** The key in a `location.hash`, or null when the address carries none. */
export function keyFromHash(hash: string): string | null {
  const key = hash.startsWith('#') ? hash.slice(1) : hash;
  return key.trim() === '' ? null : key.trim();
}
