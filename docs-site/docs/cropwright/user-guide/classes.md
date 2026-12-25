---
sidebar_position: 5
title: Classes
---

# Classes (`/p/<project>/classes`)

Add, rename, merge, deprecate and restore classes, and bind a per-class
hotkey letter (reserved action keys are rejected server-side and
client-side).

- A merge dry-run shows how many human validations carry over.
- Deprecating a class that's still referenced offers the merge dialog
  instead, preselected to the class as the merge source.
- A deprecated class that was merged shows what it was merged into, rather
  than an always-disabled Restore button.

## Renaming a class

A label follows the class you chose. Renaming the class changes the name your
items show and nothing else.

- **Labels stay.** Labels made by a person, an import or the vision model before
  the rename belong to the renamed class, and so do frozen test items. No
  recompute is needed.
- **A detector that still says the old name** feeds the renamed class, as long as
  no class holds the old name now and only one class ever had it. If you merged
  the renamed class, the merge target gets it. If you deprecated it, nothing is
  created for that name.
- **You may give the old name to a new class.** Old labels do not move to it. New
  detections of that name do.
- **A region profile finds its class by name.** If you rename that class, a class
  with the profile's name is created again.

### An item with no class after a rename

When it cannot be told which class a stored name means, the item shows no class
rather than a guess. This happens to a few old records that hold a name without a
class number, after that name was given to a second class. The label itself is
kept. The API marks the item `class_unresolved`; no screen shows the reason. To
fix it, label the item again. If the two classes are the same thing, merging one
into the other also does it: a merge computes the project's items without a class
again. A merge is refused while the class merged away holds frozen test items.

## Proposals

Lists VLM-proposed terms the class registry doesn't have yet: create a new
class from one, or map it onto an existing class — either resolves every
pending item that proposed the term (a dry-run shows the real count first),
undoable with `Z`. Flagged terms (an existing class, a generic parent, or a
non-object) get no create action, only a served reason and, for an
existing-class match, a one-click map.

<Screenshot name="app/workspace-classes-1440.webp" alt="Cropwright Classes" caption="Classes — registry, hotkeys and proposals" />
