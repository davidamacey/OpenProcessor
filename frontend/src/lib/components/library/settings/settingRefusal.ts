/**
 * The last settings write the server refused, handed down from the settings page so the refusal
 * shows beside the control that made it, however far down the page that is.
 */
import { createContext } from 'svelte';
import type { SettingsChange } from '$lib/api_librarySettings';

export type SettingField = keyof SettingsChange;

export interface SettingRefusalState {
  readonly refusal: { fields: readonly string[]; text: string } | null;
  reload(): void;
}

export const [getSettingRefusal, setSettingRefusal, hasSettingRefusal] =
  createContext<SettingRefusalState>();
