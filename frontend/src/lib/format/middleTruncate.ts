/** A long name shortened in the middle with an ellipsis, so both its start and its end stay
 *  readable ("Canon EOS R5 Ma…ody)"); callers keep the whole name in a tooltip. */
export function middleTruncate(text: string, max: number): string {
  if (text.length <= max) return text;
  const keep = Math.max(2, max - 1);
  const head = Math.ceil(keep / 2);
  const tail = keep - head;
  return `${text.slice(0, head)}…${text.slice(text.length - tail)}`;
}
