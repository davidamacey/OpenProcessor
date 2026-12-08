/**
 * How large each family of grids draws its tiles: one rung of the ladder (`tileLadder.ts`) per
 * family, kept in the person's interface preferences (`uiPreferencesStore`) so a choice follows
 * them to every device. Moving the slider (`preview`) changes the grid at once; letting go
 * (`commit`) saves.
 */
import { clampRung, cropSide, scaledPx, type TileFamily } from '$lib/library/tileLadder';
import { uiPreferencesStore } from '$lib/uiPreferences.svelte';

class TileSizeStore {
  rung(family: TileFamily): number {
    return uiPreferencesStore.value.tile_size[family];
  }

  /** `base` pixels at the family's rung. Reactive: a grid that calls it in a derived value lays
   *  out again when the person moves the slider. */
  px(family: TileFamily, base: number): number {
    return scaledPx(base, this.rung(family));
  }

  /** The long side of the crop thumbnail the workspace cards ask for. */
  cropSide(): number {
    return cropSide(this.rung('workspace'));
  }

  preview(family: TileFamily, rung: number): void {
    uiPreferencesStore.preview({ tile_size: { [family]: clampRung(rung) } });
  }

  commit(family: TileFamily, rung: number): Promise<void> {
    return uiPreferencesStore.commit({ tile_size: { [family]: clampRung(rung) } });
  }

  bigger(family: TileFamily): Promise<void> {
    return this.commit(family, this.rung(family) + 1);
  }

  smaller(family: TileFamily): Promise<void> {
    return this.commit(family, this.rung(family) - 1);
  }
}

export const tileSizeStore = new TileSizeStore();
