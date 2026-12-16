/**
 * State of one review queue of an auto-label loop: the served items, the person's answers
 * sent in batches, and the time they spent on each item. Thin by design: the server decides
 * which items are served, what a decision does and what is refused; this class only keeps the
 * order, measures the active time and relays the answers.
 */
import { getClasses } from '$lib/api_classes';
import { getLoopReviewPage, postLoopReviewDecisions } from '$lib/api_assistLoop';
import { ApiError } from '$lib/api_errors';
import {
  MAX_ACTIVE_MS,
  MAX_REVIEW_DECISIONS,
  type ReviewDecision,
  type ReviewDecisionIn,
  type ReviewItem,
  type ReviewQueue,
  type ReviewQueueSizes,
  type ReviewRefusal,
} from '$lib/types_assistLoop';

export interface AssistLoopReviewDeps {
  page: typeof getLoopReviewPage;
  decide: typeof postLoopReviewDecisions;
  classes: typeof getClasses;
  /** Milliseconds, monotonic enough for a stopwatch; replaced by a fake in tests. */
  now: () => number;
  /** Decisions held back until this many are ready (the end of the queue sends the rest). */
  batchSize: number;
}

const DEFAULT_DEPS: AssistLoopReviewDeps = {
  page: getLoopReviewPage,
  decide: postLoopReviewDecisions,
  classes: getClasses,
  now: () => performance.now(),
  batchSize: 10,
};

const PAGE = 50;

/** Words for the refusals the server answers per item (`ReviewDecisionResult.reason`). */
export const REFUSAL_TEXT: Record<ReviewRefusal, string> = {
  item_locked:
    "A person, a validated import or the test holdout owns this item's class, so it was left as it is.",
  not_a_label_of_this_loop: 'This item is no longer a label of this loop.',
  class_not_in_registry: 'That class is not one of the project classes.',
};

export interface ReviewRefusalNote {
  itemId: string;
  text: string;
}

export class AssistLoopReviewController {
  items = $state<ReviewItem[]>([]);
  index = $state(0);
  pending = $state<ReviewQueueSizes | null>(null);
  classNames = $state<string[]>([]);
  loading = $state(true);
  error = $state<string | null>(null);
  /** Decisions the server recorded or already held; refused ones are not counted. */
  decidedCount = $state(0);
  refusals = $state<ReviewRefusalNote[]>([]);
  /** The label operation of the newest batch, for the undo the server offers. */
  lastOpId = $state<string | null>(null);

  #cursor: string | null = null;
  #buffer: ReviewDecisionIn[] = [];
  #flushing: Promise<void> = Promise.resolve();
  #visible = true;
  #activeMs = 0;
  #since: number | null = null;
  #disposed = false;

  constructor(
    readonly loopId: string,
    readonly queue: ReviewQueue,
    private readonly deps: AssistLoopReviewDeps = DEFAULT_DEPS,
  ) {}

  get current(): ReviewItem | null {
    return this.items[this.index] ?? null;
  }

  /** The blind audit never shows the machine class, whatever the page carried. */
  get showsClass(): boolean {
    return this.queue === 'verify';
  }

  get done(): boolean {
    return !this.loading && this.index >= this.items.length && this.#cursor === null;
  }

  async load(): Promise<void> {
    this.loading = true;
    this.error = null;
    try {
      const [page, classes] = await Promise.all([
        this.deps.page(this.loopId, this.queue, { limit: PAGE }),
        this.deps.classes(),
      ]);
      if (this.#disposed) return;
      this.items = page.items;
      this.index = 0;
      this.pending = page.pending;
      this.#cursor = page.next_cursor;
      this.classNames = classes.classes.filter((c) => !c.deprecated).map((c) => c.name);
      this.#startClock();
    } catch (e) {
      this.error = errorText(e);
    } finally {
      this.loading = false;
    }
  }

  /** Call with `document.visibilityState === 'visible'`; hidden time is not review time. */
  setVisible(visible: boolean): void {
    if (visible === this.#visible) return;
    this.#visible = visible;
    if (visible) this.#startClock(true);
    else this.#stopClock();
  }

  /** Answer the item on screen. `correct` needs a class; the blind audit has no `accept`. */
  decide(decision: ReviewDecision, className: string | null = null): void {
    const item = this.current;
    if (!item || this.loading) return;
    if (decision === 'correct' && !className) return;
    if (decision === 'accept' && this.queue === 'blind_audit') return;
    this.#buffer.push({
      item_id: item.crop_id,
      queue: this.queue,
      decision,
      class_name: decision === 'correct' ? className : null,
      served_at: item.served_at,
      active_ms: this.#takeActiveMs(),
    });
    this.index += 1;
    this.#startClock();
    if (this.index >= this.items.length && this.#cursor !== null) void this.#more();
    if (
      this.#buffer.length >= Math.min(this.deps.batchSize, MAX_REVIEW_DECISIONS) ||
      this.done
    )
      void this.flush();
  }

  /** Send what is held back; a failure keeps it for the next call. */
  flush(): Promise<void> {
    this.#flushing = this.#flushing.then(() => this.#send());
    return this.#flushing;
  }

  dispose(): void {
    this.#disposed = true;
  }

  async #send(): Promise<void> {
    const batch = this.#buffer.splice(0);
    if (batch.length === 0) return;
    try {
      const answer = await this.deps.decide(this.loopId, batch);
      this.error = null;
      if (answer.op_id) this.lastOpId = answer.op_id;
      for (const r of answer.results) {
        if (r.status === 'refused') {
          this.refusals.push({
            itemId: r.item_id,
            text: r.reason ? REFUSAL_TEXT[r.reason] : 'The item was not changed.',
          });
        } else {
          this.decidedCount += 1;
        }
      }
    } catch (e) {
      this.#buffer.unshift(...batch);
      this.error = errorText(e);
    }
  }

  async #more(): Promise<void> {
    const cursor = this.#cursor;
    if (cursor === null) return;
    this.loading = true;
    try {
      const page = await this.deps.page(this.loopId, this.queue, { cursor, limit: PAGE });
      if (this.#disposed) return;
      this.items = [...this.items, ...page.items];
      this.#cursor = page.next_cursor;
    } catch (e) {
      this.error = errorText(e);
    } finally {
      this.loading = false;
    }
    if (this.done) void this.flush();
  }

  #startClock(resume = false): void {
    if (!resume) this.#activeMs = 0;
    this.#since = this.#visible && this.current ? this.deps.now() : null;
  }

  #stopClock(): void {
    if (this.#since !== null) this.#activeMs += this.deps.now() - this.#since;
    this.#since = null;
  }

  #takeActiveMs(): number {
    this.#stopClock();
    return Math.min(MAX_ACTIVE_MS, Math.max(0, Math.round(this.#activeMs)));
  }
}

function errorText(e: unknown): string {
  return e instanceof ApiError ? e.message : 'The review could not reach the server.';
}
