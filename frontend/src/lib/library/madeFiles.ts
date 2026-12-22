/**
 * The video and zip this tab has started, so a dialog opened again finds its file: no route
 * lists them. Per tab (`sessionStorage`) and per scope (project), ids only; the server still
 * decides whether each can be read.
 */
import { scoped } from '$lib/api';

const KEY = 'cropwright.madeFiles';

function read(): Record<string, unknown> {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? '{}') as Record<string, unknown>;
  } catch {
    return {};
  }
}

export function madeFile<T>(name: string): T | null {
  return (read()[`${scoped()} ${name}`] as T | undefined) ?? null;
}

/** Keeps `value` under `name`; `null` forgets it. */
export function keepMadeFile(name: string, value: object | null): void {
  const all = read();
  if (value) all[`${scoped()} ${name}`] = value;
  else delete all[`${scoped()} ${name}`];
  try {
    sessionStorage.setItem(KEY, JSON.stringify(all));
  } catch {
    // storage full or off: the file is found again only while the dialog is open
  }
}
