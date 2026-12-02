/** Where to go after signing in: the `return_to` the 401 branch wrote, only if it is a path of
 *  this app (a leading `//` or `/\` would leave the site). The server checks it again. */
export function safeReturnTo(raw: string | null): string {
  if (!raw || !raw.startsWith('/') || raw.startsWith('//') || raw.startsWith('/\\')) {
    return '/';
  }
  return raw;
}
