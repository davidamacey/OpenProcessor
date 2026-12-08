---
sidebar_position: 0
title: Label and train your own classes
---

# Label and train your own classes

A **workspace** project turns photos into a model that knows your classes. The detector finds objects, the
workspace groups look-alike objects into clusters, you name the clusters, and a model is trained on what you
confirmed. This page is the whole loop in order; each step links to its page.

Switch to the workspace with **Workspace** in the top bar. Create a project there (**Projects**, or the
project switcher) if you have none.

## 1. Bring photos in

Open **Data, Ingest**, drop photos or a folder on **Upload**, and press **Start**. **Server folder** and
**Sources** read photos where they already are; **Import dataset** brings labeled data in. Each photo is
read once: the detector finds the objects, and each object gets a vector for grouping.
See [Ingest](./ingest.md).

<Screenshot name="app/workspace-ingest-1440.webp" alt="The Ingest page with the upload box" caption="Ingest: upload, server folder, sources, import and activity" width={1440} height={900} />

## 2. Follow the Next steps

The **Dashboard** lists the loop in order: add images, create classes from the detector, cluster the items,
activate a clustering, label, give each class a hotkey, find near-duplicates, export, train, draw an audit
sample. A finished step is one muted line; the first open step has the button that does it.
See [Dashboard](./dashboard.md).

<Screenshot name="app/workspace-dashboard-1440.webp" alt="The Dashboard with the Next steps list" caption="Dashboard: the next step, and what the dataset holds" width={1440} height={900} />

## 3. Label by cluster

Open **Workspace**. **Clusters** shows one card per cluster: its dominant class, cohesion and size. Open a
cluster, select the cards that belong (click, Shift+click for a range, `A` for the page), press **Assign
class**, check the count in the dry run and **Apply**. `Z` undoes the last step. One decision labels many
objects at once.

<Screenshot name="app/workspace-clusters-1440.webp" alt="The Workspace Clusters view" caption="Workspace, Clusters: queues and classes at the left, cluster cards, details at the right" width={1440} height={900} />

**Check machine labels** (and the other queues in the rail) is **Review**: one item at a time, with the
detector's or the VLM's suggestion. A suggestion is not a label until a person confirms it. See
[Workspace](./workspace.md), [Review](./review.md) and [Assist](./assist.md).

<Screenshot name="app/workspace-review-1440.webp" alt="The Review view on the machine-label queue" caption="Review: one item at a time, keyboard-first" width={1440} height={900} />

## 4. Keep the classes tidy

**Data, Classes** lists every class with its count and **Hotkey**. Add, rename, merge or retire a class.
Class identity is the name everywhere: a model, an export and an import all match classes by name.
See [Classes](./classes.md).

<Screenshot name="app/workspace-classes-1440.webp" alt="The Classes page" caption="Classes: name, group, hotkey, validated and total objects" width={1440} height={900} />

## 5. Check the data, then export

**Data quality, Ready to train** answers "can I train on this?": enough checked examples per class, a fair
test set, machine labels checked. Each blocking item has a button that fixes it. Then **Training, Export**:
**Freeze test set** keeps a group of checked objects back so training never sees them, and **Export** writes
a YOLO dataset. See [Export](./export.md) and [Data quality](./quality.md).

<Screenshot name="app/workspace-quality-1440.webp" alt="The Ready to train checks" caption="Data quality: blocking items and warnings before you train" width={1440} height={900} />

## 6. Train and promote

**Training, Train** shows the exported set, the classes with enough data, model size and GPU, and a preflight.
Start the run, follow the log, read the results (per-class table, confusion matrix), and **Promote** the model
to serve it. **Find disagreements** scores the pool with the new model so the next Review queue shows where
the model and the labels differ. See [Train](./train.md) and [Models](./models.md).

<Screenshot name="app/workspace-train-1440.webp" alt="The Train page before an export exists" caption="Train: preflight, runs and cohorts (it asks for an export first)" width={1440} height={900} />

## Limits

- Training needs the `trainer` tier and a GPU; the page says what is missing.
- Labels from a person, an import or the frozen test set are never overwritten by an automatic step.
- To label photos from a photo library, [send them to a project](../../guides/send-to-project.mdx).
