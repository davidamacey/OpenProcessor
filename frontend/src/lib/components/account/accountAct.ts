import { apiErrorText } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';
import { CeremonyCancelled } from './passkeyCeremony';
import { StepUpCancelled, stepUp } from './stepUp.svelte';

/**
 * Runs one account act with the step-up dialog behind it. A done act shows `done` as a toast and
 * returns its value; a refusal shows the served sentence; a person who closed the step-up dialog
 * gets no message (they chose not to). A failed or cancelled act returns null.
 */
export async function accountAct<T>(
  act: () => Promise<T>,
  done: string,
): Promise<{ value: T } | null> {
  try {
    const value = await stepUp.run(act);
    toastStore.success(done);
    return { value };
  } catch (e) {
    if (!(e instanceof StepUpCancelled || e instanceof CeremonyCancelled))
      toastStore.error(apiErrorText(e));
    return null;
  }
}
