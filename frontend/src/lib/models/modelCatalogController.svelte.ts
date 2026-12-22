/**
 * The Models screen's state: the served catalog, the switch being saved, and the load, unload and
 * delete of one model. The server decides what may change; a refusal is shown as served.
 */
import { StepUpCancelled, stepUp } from '$components/account/stepUp.svelte';
import { getServerSettings, patchServerSettings } from '$lib/api_admin_settings';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import { deleteServedModel, loadServedModel, unloadServedModel } from '$lib/api_models';
import { getModelCatalog, type CatalogModel, type ModelCatalog } from './modelCatalog';

/** One model the engine holds loaded, on a `model_memory_full` refusal. */
export interface LoadedModel {
  name: string;
  /** Null when the engine does not say. */
  mib: number | null;
  /** Why the refused call could not take it off the card; null when it could. */
  heldBy: 'in_callers_list' | 'in_use' | null;
}

/**
 * The server's answer about one model: a message, or a refusal. The figures and names are served
 * with `model_memory_full` only.
 */
export interface ModelAnswer {
  name: string;
  words: string;
  refused: boolean;
  neededMib: number | null;
  freeMib: number | null;
  resident: LoadedModel[];
}

export interface ModelCatalogDeps {
  read: typeof getModelCatalog;
  settings: typeof getServerSettings;
  patch: typeof patchServerSettings;
  /** Runs a change that may ask for a fresh proof of identity. */
  confirm: <T>(act: () => Promise<T>) => Promise<T>;
  load: typeof loadServedModel;
  unload: typeof unloadServedModel;
  remove: typeof deleteServedModel;
}

const DEFAULT_DEPS: ModelCatalogDeps = {
  read: (signal) => getModelCatalog(signal),
  settings: (signal) => getServerSettings(signal),
  patch: (body) => patchServerSettings(body),
  confirm: (act) => stepUp.run(act),
  load: (name) => loadServedModel(name),
  unload: (name) => unloadServedModel(name),
  remove: (name) => deleteServedModel(name),
};

const said = (name: string, words: string, refused: boolean): ModelAnswer => ({
  name,
  words,
  refused,
  neededMib: null,
  freeMib: null,
  resident: [],
});

function refusalOf(name: string, e: unknown): ModelAnswer {
  const d = structuredDetail<{
    error: string;
    message: string;
    needed_mib?: number | null;
    free_mib?: number | null;
    resident?:
      { name: string; mib: number | null; held_by: LoadedModel['heldBy'] }[] | null;
  }>(e);
  return {
    ...said(name, apiErrorText(e), true),
    neededMib: d?.needed_mib ?? null,
    freeMib: d?.free_mib ?? null,
    resident: (d?.resident ?? []).map((r) => ({
      name: r.name,
      mib: r.mib,
      heldBy: r.held_by,
    })),
  };
}

export class ModelCatalogController {
  catalog = $state.raw<ModelCatalog | null>(null);
  loadError = $state.raw<unknown>(null);
  /** The model an action (load, unload, delete) is running for. */
  busy = $state<string | null>(null);
  /** The server's answer to the last change. */
  answer = $state.raw<ModelAnswer | null>(null);
  #switching = $state.raw<{ name: string; on: boolean } | null>(null);
  #deps: ModelCatalogDeps;
  #abort = new AbortController();
  #reads = 0;

  constructor(deps: ModelCatalogDeps = DEFAULT_DEPS) {
    this.#deps = deps;
  }

  /** A switch is being saved; the others wait, as each change needs the revision the last made. */
  get saving(): boolean {
    return this.#switching !== null;
  }

  /** What the switch shows: the asked value while it is saved, else the served one. */
  isOn(model: CatalogModel): boolean {
    return this.#switching?.name === model.name ? this.#switching.on : model.on;
  }

  async load(): Promise<void> {
    const read = ++this.#reads;
    try {
      const catalog = await this.#deps.read(this.#abort.signal);
      if (read !== this.#reads) return;
      this.catalog = catalog;
      this.loadError = null;
    } catch (e) {
      if (read === this.#reads && !this.#abort.signal.aborted) this.loadError = e;
    }
  }

  async setOn(name: string, on: boolean): Promise<void> {
    const catalog = this.catalog;
    if (!catalog || this.saving) return;
    this.#switching = { name, on };
    this.answer = null;
    try {
      const settings = await this.#deps.settings(this.#abort.signal);
      // The stored list changes by this one name; a name the catalog no longer lists stays.
      const others = settings.models.turned_off.filter((n) => n !== name);
      const turned_off = on ? others : [...others, name];
      await this.#deps.confirm(() =>
        this.#deps.patch({
          expected_revision: catalog.settings_revision,
          models: { turned_off },
        }),
      );
      await this.load();
    } catch (e) {
      if (!(e instanceof StepUpCancelled)) {
        this.answer = refusalOf(name, e);
        await this.load();
      }
    } finally {
      this.#switching = null;
    }
  }

  loadModel(name: string): Promise<void> {
    return this.#act(name, () => this.#deps.load(name));
  }

  unloadModel(name: string): Promise<void> {
    return this.#act(name, () => this.#deps.unload(name));
  }

  deleteModel(name: string): Promise<void> {
    return this.#act(name, () => this.#deps.remove(name));
  }

  async #act(
    name: string,
    run: () => Promise<{ message: string; success?: boolean }>,
  ): Promise<void> {
    if (this.busy) return;
    this.busy = name;
    this.answer = null;
    try {
      const done = await run();
      this.answer = said(name, done.message, done.success === false);
    } catch (e) {
      this.answer = refusalOf(name, e);
    } finally {
      await this.load();
      this.busy = null;
    }
  }

  dispose(): void {
    this.#abort.abort();
  }
}
