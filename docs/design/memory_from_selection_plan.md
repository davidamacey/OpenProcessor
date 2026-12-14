# Make a memory from selected photos or an album (after 0.8.0)

Issue: #534. Status: planned; nothing built (checked 14 Dec 2026). It is scheduled after 0.8.0 because the 0.8.0 scope is frozen.

## The user's job

Someone with a new or small library, or with photos that carry no GPS, may get no memory from the
nightly build. That build runs at 03:00 local time and needs enough photos grouped by date and
place. They want to pick photos, or an album, and get a memory now: a title draft, a cover, a slideshow
and a render. The memory should behave like any built memory.

## Design

- **One memory model.** A hand-made memory is an ordinary `memories` row with its photos. A new origin
  value, `person`, marks it. The automatic rebuild keeps such a row as it is: it never drops, merges or
  reorders it. This is the same rule the build already applies to photos the person removed or added.
- **Server route.** `POST /curation/projects/{project}/library/memories` creates a memory from either
  `{photo_ids: [...]}` or `{album_id: ...}`.
  - The list is bounded: the server serves the maximum and refuses a longer list with `422`.
  - Photo ids the person cannot see, or that are in the trash or the locked folder, are refused with
    a named code, never silently dropped.
  - Fewer photos than the served minimum is refused with `422 memory_too_few_photos`.
  - It answers the memory record. Title-draft generation and cover choice run through the same job
    the build uses, so the call returns at once.
- **Service.** The route calls `src/services/library/memories/`, the same module the build uses. It
  adds one entry point, `create_from_selection`, with no second path for titles or covers.
- **Frontend.**
  - A **Make a memory** action in the library bulk bar (`$lib/library/bulkActions.ts`) and on an
    album's page menu.
  - The label, the minimum and maximum, and refusal messages are served.
  - After the action, the app opens the new memory.
- **Contracts.** `make contracts` regenerates the OpenAPI spec and TypeScript types in the same commit.

## Tests (red first)

- The route creates a memory from photo ids and from an album, and the stored photos match the selection.
- A list longer than the maximum, fewer photos than the minimum, a photo from another library, and a
  trashed photo are each refused with their code.
- A rebuild after creation keeps the hand-made memory and its photos unchanged.
- A DB-tier plan test: the create path's selects use their indexes as `op_app`.
- Frontend: the bulk action and the album action call the route and open the memory. The component
  tests assert the label and limits come from the server.

## Standards that apply

API rules (thin handler, bounded input, typed errors, generated contract), database rules
(repositories only, plan test), Svelte rules (served labels, no client business logic).
