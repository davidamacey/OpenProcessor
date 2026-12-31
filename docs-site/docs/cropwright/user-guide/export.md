---
sidebar_position: 6
title: Export
---

# Export (`/p/<project>/export`)

- Per-class balance and trainability gaps.
- A one-shot **test-holdout freeze** — deterministic selection (a hash of
  each crop id per class), no seed input.
- **YOLO export** to a versioned directory, with served image/object/
  per-split counts and downloadable `class_registry.json`, `data.yaml` and
  `manifest.json`.
- An option to export only images whose every object is labeled, with the
  served partial-frame counts shown when present.

An export is one request, answered when the whole dataset is written. The web server waits ten
minutes for it, and a browser may give up sooner. If no answer comes back, the screen says that the
server may still be working: do not start the export again, look for it in the dataset versions on
the Train page after a while (reload the page).

Every count is the server's own — a field the backend hasn't started
recording yet renders as "—", never a misleading 0.

<Screenshot name="app/workspace-export-1440.webp" alt="Cropwright Export page" caption="Export — holdout freeze, YOLO export and split counts" />

## Limiting the export to a filter

A collapsed **Only items matching a filter** restricts the export to the
items a filter matches, and shows the backend's own count. See
[Item filter and Matching items](./item-filter.md).
