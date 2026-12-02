/**
 * Step-up: an act that needs a fresh proof of who the person is answers 403 `reauth_required`.
 * `stepUp.run(act)` opens the dialog (`ReauthDialog`), and once the person has proved it runs the
 * act again exactly once; a second `reauth_required` is shown, never looped on.
 */
import { ApiError, structuredErrorCode } from '$lib/api_errors';

export class StepUpCancelled extends Error {
  constructor() {
    super('step-up cancelled');
    this.name = 'StepUpCancelled';
  }
}

function needsStepUp(e: unknown): boolean {
  return (
    e instanceof ApiError &&
    e.status === 403 &&
    structuredErrorCode(e.body) === 'reauth_required'
  );
}

class StepUp {
  /** The dialog is open. */
  open = $state(false);
  private waiting: {
    promise: Promise<void>;
    done: () => void;
    cancel: () => void;
  } | null = null;

  async run<T>(act: () => Promise<T>): Promise<T> {
    try {
      return await act();
    } catch (e) {
      if (!needsStepUp(e)) throw e;
    }
    await this.ask();
    return act();
  }

  private ask(): Promise<void> {
    if (!this.waiting) {
      let done!: () => void;
      let cancel!: () => void;
      const promise = new Promise<void>((resolve, reject) => {
        done = resolve;
        cancel = () => reject(new StepUpCancelled());
      });
      this.waiting = { promise, done, cancel };
      this.open = true;
    }
    return this.waiting.promise;
  }

  /** The person proved it: the waiting acts run again. */
  done(): void {
    const w = this.waiting;
    this.waiting = null;
    this.open = false;
    w?.done();
  }

  cancel(): void {
    const w = this.waiting;
    this.waiting = null;
    this.open = false;
    w?.cancel();
  }
}

export const stepUp = new StepUp();
