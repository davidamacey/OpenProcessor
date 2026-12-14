/**
 * CI ratchet for the domain-neutral directive
 * (domain-neutral audit §7.2, §8): Cropwright must
 * work for any data domain, so nothing under `src/` — code, UI strings,
 * comments — names one domain (vehicles). Plates are a built-in feature of the photo library (owner,
 * 6 and 11 December 2026), like faces, and are not scanned. Comments count
 * too: the scan reads raw source text. (Deployment-specific names and
 * numbers are caught by a separate, repo-wide leak gate, not here.)
 *
 * `ALLOWED` is exact and per-file, each entry with the reason it is
 * allowed. Domain profiles live under `examples/` (outside `src/`, never
 * bundled), so most entries are this file, the one test that exercises
 * those examples, and test fixtures that mirror a real backend response
 * verbatim (a served class/model name is approved content — see each
 * entry's reason). Never add an entry to make a red run green — fix the
 * file.
 *
 * Mutation-check: add a `// vehicle` line to a scratch copy of any product
 * file under `src/` and this test goes red.
 *
 * Also scanned: the
 * §8 car/vehicle sweep — our own hardcoded copy and test fixture class
 * names, not served data (see VEHICLE_DOMAIN_PATTERN below for exactly
 * which words and why). `Gemma`/`SAM3` are deliberately NOT scanned here:
 * per owner direction, a served model/detector id (`gemma-4-e4b`, `sam3`,
 * their vocabulary-served display labels) is approved content, and nearly
 * every remaining occurrence of those two words in `src/` is exactly that
 * — a test fixture mirroring `GET {API_PREFIX}/regions/vocabulary`'s
 * `chain_actors`. A bare-word scan for them would flag those fixtures,
 * not a real leak, and balloon this allow-list for no signal; our own
 * hardcoded copy naming them was fixed by hand instead (audit §8).
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const here = path.dirname(fileURLToPath(import.meta.url));
const srcRoot = path.resolve(here, '..');

/** §8 sweep: the car/vehicle domain words our own copy and test fixtures
 *  used to hardcode (audit §8 grep: `vehicle`, `sedan|suv|bmw|motorcycle`).
 *  Word-bounded so it doesn't false-positive on unrelated words (e.g.
 *  `\bcar\b` doesn't match `cargo`/`cars`/`scar`); `classic_car`/
 *  `sports_car`/`dumptruck` are matched as substrings since they're
 *  compound identifiers, not standalone words. `sidecar` is not on the list: in a photo library it is the
 *  metadata file beside a photo (an XMP sidecar), product vocabulary, not a vehicle. */
const VEHICLE_DOMAIN_PATTERN =
  /\b(vehicle|sedan|suvs?|motorcycle|bmw|audi|honda|porsche|subaru|pickup|coupe|car)\b|classic_car|sports_car|dumptruck/i;

/** Owner decision of 6 December 2026: looking vehicles up by their plate text is a first-class
 *  feature of the photo library, used like People. Vehicle is a product word in the library's
 *  screens and the code that serves them, so these exact files may use it. Each entry is one file
 *  of that feature (the Vehicles pages, the plate panel and boxes that name them, the viewer, the
 *  navigation and their tests); a file outside this list still fails the scan. */
const VEHICLE_FEATURE_FILES: readonly string[] = [
  'lib/api_libraryPlates.ts',
  'lib/api_libraryVehicles.test.ts',
  'lib/api_libraryVehicles.ts',
  'lib/components/library/settings/PlateTextAdmin.test.ts',
  'lib/components/library/settings/PlateTurnOnEstimate.svelte',
  'lib/components/library/vehicles/RelatedVehicleList.svelte',
  'lib/components/library/vehicles/RelatedVehicleList.test.ts',
  'lib/components/library/vehicles/VehicleMap.svelte',
  'lib/components/library/vehicles/VehicleMap.test.ts',
  'lib/components/library/vehicles/VehicleNearby.svelte',
  'lib/components/library/vehicles/VehicleScreen.svelte',
  'lib/components/library/vehicles/VehicleScreen.test.ts',
  'lib/components/library/vehicles/VehicleSightingRow.svelte',
  'lib/components/library/vehicles/VehicleTimeline.svelte',
  'lib/components/library/vehicles/VehicleTimeline.test.ts',
  'lib/components/library/vehicles/VehicleTogether.svelte',
  'lib/components/library/vehicles/VehiclesScreen.svelte',
  'lib/components/library/vehicles/VehiclesScreen.test.ts',
  'lib/components/library/video/VideoPlatesPanel.svelte',
  'lib/components/library/video/VideoPlatesPanel.test.ts',
  'lib/components/library/viewer/DrawFace.svelte',
  'lib/components/library/viewer/DrawPlateDialog.svelte',
  'lib/components/library/viewer/DrawPlateDialog.test.ts',
  'lib/components/library/viewer/PhotoViewer.svelte',
  'lib/components/library/viewer/ViewerPicture.svelte',
  'lib/components/library/viewer/ViewerToolbar.svelte',
  'lib/components/ui/iconRegistry.ts',
  'lib/library/navEntries.ts',
  'lib/library/plateReadings.svelte.test.ts',
  'lib/library/plateReadings.svelte.ts',
  'lib/library/vehiclesView.test.ts',
  'lib/library/vehiclesView.ts',
  'lib/library/viewerContext.ts',
  'lib/navigation/screenTitle.ts',
  'lib/plateText/wordsStore.svelte.ts',
  'lib/projectPaths.ts',
];
const VEHICLE_FEATURE_REASON =
  "first-class library feature (owner decision of 6 December 2026): the vehicles found by their plate text are product words of this file's screens";

/** `src/`-relative path -> why it may still match. */
const ALLOWED: Record<string, string> = {
  'lib/domainNeutral.scan.test.ts': 'this file: it spells out the patterns it scans for',
  'lib/test/fixtures/trainRun.ts':
    "real served fixtures captured verbatim from a live train run (see the file header) — the class names in its per-class table are that deployment's own registry, not domain fiction",
  'lib/test/fixtures/processingVideoServed.json':
    "a served response captured verbatim: the setting descriptions are the backend's own text about reading the plates on vehicles in videos (a first-class library feature, owner decision of 6 December 2026)",
  ...Object.fromEntries(VEHICLE_FEATURE_FILES.map((f) => [f, VEHICLE_FEATURE_REASON])),
};

function walk(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) walk(full, out);
    else out.push(full);
  }
  return out;
}

function rel(file: string): string {
  return path.relative(srcRoot, file).split(path.sep).join('/');
}

function offendingLines(file: string): string[] {
  return readFileSync(file, 'utf-8')
    .split('\n')
    .map((line, i) => ({ line, n: i + 1 }))
    .filter(({ line }) => VEHICLE_DOMAIN_PATTERN.test(line))
    .map(({ line, n }) => `${rel(file)}:${n}: ${line.trim()}`);
}

// Product source and tests alike: a test fixture in one domain is a
// domain leak too (audit §4.4 — tests use the neutral widget/tag domain).
const scanned = walk(srcRoot).filter((f) => /\.(ts|svelte|js|json|css|html)$/.test(f));

describe('domain-neutral source (audit §7.2)', () => {
  it('scans a real tree', () => {
    expect(scanned.length).toBeGreaterThan(100);
  });

  it('names no single data domain outside the allow-list', () => {
    const offenders = scanned
      .filter((f) => !(rel(f) in ALLOWED))
      .flatMap((f) => offendingLines(f));
    expect(offenders).toEqual([]);
  });

  it('every allow-listed file exists and still needs its entry', () => {
    for (const file of Object.keys(ALLOWED)) {
      const full = path.join(srcRoot, file);
      expect(
        offendingLines(full),
        `${file} no longer matches; drop it from ALLOWED`,
      ).not.toEqual([]);
    }
  });
});
