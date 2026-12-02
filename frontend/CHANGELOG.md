# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Backup (`/library/backup`, in the sidebar's server group after Health): a card per backup target with the server's own sentence about its state, the last good backup, the last backup, the next one, the size, the schedule, the copies kept, what is copied and what is left out, "Back up now" and "Check now" (each starts its job, follows it and says how it ended in the server's words), editors for the time zone, hour, how often, copies kept, how often a copy is checked and what is copied (only the changed fields are sent), the recent runs and the restore points (`GET /backup`, `PATCH /backup/targets/{id}`, `GET /backup/targets/{id}/runs`, `GET /backup/targets/{id}/restore_points`, `POST /backup/targets/{id}/run`, `POST /backup/targets/{id}/verify`). A restore opens a dialog with the point's summary, the time it takes and what would be lost since it, and its button works only when the field equals the served phrase (`POST /backup/restore`; the server compares it again and its refusal is shown). The library kept from before a restore has "Undo the restore" and "Free the space", each asking once with the served sentence and the size (`POST /backup/restore/undo`, `/discard_previous`). With no target the page says how to add one, in the served words.
- While the server is in maintenance (a restore), every page shows it: offline, one calm screen over everything with the served label and message, the step of steps and the time since it began; read only, a slim banner, with the acts that would write turned off and the served sentence as the reason. A 503 whose body says `error: "maintenance"` is thrown at once instead of retried, and `GET /maintenance` is read every 2 seconds (one read at a time, every 10 seconds after 5 failures in a row) until the server is open, then the page is reloaded. After a restore starts, its job is watched until the server enters maintenance, so a restore that did not begin says why.
- The print dialog's memory list is read with `mark_seen=false`, so choosing a memory to print no longer clears its "new" mark in the memories list.
- "Make a book or calendar" is an act on the memory page (beside Make video), the album page (beside Edit album) and, for a selection of photos, the More menu of the selection bar. Each opens the create dialog with its photos already chosen, so the person only picks the kind, the profile and the size. A selection of more than 5,000 single photos comes as several parts and the entry is off with "choose fewer photos".
- The page editor has an Export panel: it says in the profile's own words what the file is, counts the photos that will print soft or low (the server's sentence, with a link to each photo's page), refuses while a photo can no longer be printed (with a link to each such page), and on Export (`POST {L}/prints/{print_id}/export`) follows the file (`GET {L}/prints/{print_id}/output`) to its size, pages and download link, or to the served reasons it failed. A file made from an earlier layout (`layout_revision` behind the document's) is marked out of date and has no link.
- The audit has views of the print screens (`e2e/audit/prints_views.py`): the list in its loading, empty, failed and many states, the create dialog for each kind, and the page editor with a spread, a calendar, a document still laid out, a failed layout, a photo that can no longer be printed, 181 pages, the swap, crop, layout, add-page and remove dialogs and the document changed elsewhere. The stubbed tests of the screens are `e2e/stubbed/library/test_prints.py`, on `prints_stub.py`.
- The page editor edits pages: Change layout shows the server's templates for this kind of document that hold the same number of photos as the page, each drawn from its served boxes, and puts the chosen one on the page; Add a page after this one starts a page from any served template; Move earlier and Move later (and a drag in the page strip, by pointer or touch) send the new page order; Remove page asks once and says how many photos go with it. The words of a page the server marks editable (a title, a caption) are edited in a box limited to the served length, saved on their own, with the server's sentence under a text it refused and what was typed kept when the document changed elsewhere.
- The page editor edits one photo at a time (`PUT {L}/prints/{print_id}` with the revision on screen): Swap photo opens the picker on the server's candidates for that slot, each marked with the server's sentence for how sharp it would print there; Adjust crop shows the whole photo with the crop marked on it, moved by a drag (touch included, the page does not scroll under a finger) or the arrow keys and zoomed with plus and minus or the zoom buttons, and sends a rectangle, the server's sentence shown when it refuses; Reset to automatic hands a photo the person had chosen back to the layout. A change behind the server's revision shows its sentence (or "changed elsewhere") with Reload; any other refusal of a one-press act is shown on the page and can be dismissed. A photo that can no longer be printed can be swapped but not cropped.
- A page of a print document is drawn from the geometry the server serves (`PageView`): shapes, photo slots and texts at their millimetres scaled to the view width, the photo placed so that the served crop fills its slot (or whole inside it when the server fitted it whole), boxes that grow into the bleed clipped at the page edge. A resolution badge (`ResolutionBadge`) shows the server's sentence for a photo's level, tinted by the level, with the pixels per inch as its tooltip.
- The page editor (`/library/prints/{print_id}`) shows a document: its pages as they lie open (a left page beside its right page by the served `side`, a cover alone, one page at a time when the screen is narrow), previous and next page, a strip of every page to jump to with a mark on pages that carry a served warning, the resolution of the selected photo and the server's warning when a photo can no longer be printed. A document still being laid out is followed until it is ready; a layout that failed shows the server's sentence. It reads only; its acts follow.
- The photo picker (`PhotoPickDialog`) takes a heading and a `single` mode: one choice at a time (radio buttons), handing back that one photo, with the caller's own submit words and a tone for each served mark. The add dialogs of memories and albums look and behave as before. A page's photo in a book is swapped with it.
- A dialog starts a printed document (`PrintCreateDialog`): the kind (photo book, printed calendar, prints, collage or contact sheet) with the served sentence of each, the photos to start from (a memory, an album or a range of dates, or a source the caller already has, such as a selection), an optional title, the kind's own options (captions; year, first month, week start, holidays and birthdays; print sizes and border; columns, file names and dates), and the served profile and page size with the profile's own description. Start posts `POST {L}/prints`, follows the document while the server lays out its pages (`GET {L}/prints/{print_id}`) and opens the editor. A refusal or a failed layout shows the server's sentence. The routes are listed as pending their backend lane in the endpoint catalog test.
- Prints and books is listed under Create in the library sidebar and the command palette (`/library/prints`, and `/library/prints/{print_id}` for one document), with a printer icon and the icons of the kinds it makes (book, collage, contact sheet). The list shows a card per document (cover, title, the served kind label, the page count) with a mark while its pages are being laid out, when the layout failed and for the state of its newest export, newest first with "Show more" by the served cursor (`GET {L}/prints?after=`). With nothing made yet it names the kinds the library can make in the server's words. "Make a book or calendar" opens the dialog. The page editor shows an empty state until it lands.
- A video opens in the photo viewer as a pane in place of the picture (`VideoPane`): the player with its poster, scrubbing previews and captions, where the analysis stands in the server's words (a line with a progress bar while it runs, the served reason when it was refused), the people seen in it with the served words of each span (pressing a span moves the player there), and, for a video with a track, "Show on the map", which opens its map page. A video opened from a search lists its moments (`GET {L}/videos/{image_id}/moments?q=`, the served time and reason of each) and the player opens at the best one. The zoom, face and text acts are not offered for a video. The viewer tells a video by `media_kind` on the photo's detail, which the contract does not name yet (assumed, read in `lib/library/mediaKind.ts`). The video's map page shows the same analysis line and people.
- A search hit of a video says the time and reason of its best moment on the tile (`moment`: `time_words` and `why_words`, served), and the whole sentence is the tile's tooltip.
- A video tile shows a play mark and its served length in words (`duration_words`) at the bottom right. A video with a served preview (`preview_url`, null until it is prepared) plays it muted after the pointer has rested on the tile for 300 ms, as a Live Photo's clip does (never for a finger, never when less motion is asked for, never with sound). While the poster does not load, the tile shows a video mark in place of a broken picture. A press on a touch screen still selects with a long press, so no touch preview is added.
- A video goes to the trash as a photo does: the video page's "Move to trash" applies at once with the served count and Undo (`POST {L}/photos/trash`), and the Trash screen has a Photos tab (videos among them) and a Tracks tab; the separate Videos tab and the video trash and restore calls are gone (the backend deletes `POST {L}/videos/trash` and `/restore`). The page of a track links to its videos by `image_id`.
- Videos are in the library: a Videos entry in the sidebar (`/library/videos`) lists the library narrowed to videos (`media_kind`, assumed on the list filters until the backend lane merges), and a video's page is addressed by its `image_id` (`/library/videos/{image_id}`, was `video_id`). The player shows the served poster before playback, the scrubbing previews from the served storyboard (`storyboard_url`, a default `metadata` track labelled `thumbnails`, as the Video.js 10 thumbnails guide describes) and a captions button and menu from the served caption tracks (`<track kind="captions">`, each with its served label and language). The tracks are added only once the player has attached to its media element, as the source is. New icons: `duration`, `captions`, `trim`, `highlight`.
- Share pages and share answers leave Cropwright's nginx with `Referrer-Policy: no-referrer` and `X-Robots-Tag: noindex, nofollow, noarchive`, together with the security headers: the exact `/s` and the prefix `/s/` (the app shell, never cached; the bare prefix `/s` is not used because it also matches `/settings`, `/search` and `/shared`) and the share API (`<prefix>/s/...`, `<prefix>/shared/...`). The share API passes the connection's address as `X-Forwarded-For` (replacing what a visitor wrote, so the API's limits cannot be dodged with a forged header); the three small visitor requests (`open`, `password`, `me`) take at most 4k of body; a share upload keeps the ingest size, timeout and unbuffered stream. A new `robots.txt` keeps crawlers off `/s/` and the API prefix (the entrypoint fills in the prefix). `src/lib/nginxShare.test.ts` checks it all against the shipped conf.
- Sharing, the owner's side (chapter 15): `$lib/api_sharing.ts` holds every sharing call (the owner's, the signed-in person's, a recipient's and a link visitor's; a link key goes only in the body of the open call), the library sidebar has "Links and partners" (`/library/sharing`), and the icon set has `share`, `user-plus`, `mail` and `message-circle`.
- Sharing screens for the owner (chapter 15): an album's "Share" act opens a dialog with People (add a person or group with a role, change or remove it, what they see and do, the served line about photos that are not shared) and Link (the album's links, "Make a link" with expiry, password, custom address, what visitors see, downloads and uploads, and the one-time address with Copy). "Links and partners" (`/library/sharing`) lists the library's links (keyset paging, new address, stop, remove what guests added) and the partners (add, details, downloads, stop). A person's page has a "Same person in shared libraries" panel (accept, refuse, undo, look again) and the menu act "Never share this person". Components for the account's groups and email sections and the admin's remote-access page are in `components/sharing/owner/`, waiting for chapter 13's account and admin routes.
- The Server group has a Phones page (`/library/phones`): every phone that backs up into the library with the served state word (`state_label`), its last backup, backed-up, waiting and failed counts and last error, the served feed sentence when the feed is held back, "Show more phones" by the served cursor, and Forget (one question, then the row leaves; the server's refusal is shown). "Connect a phone" shows the QR code of the served connection payload (`GET {L}/phone/connect`: server address and library, never a credential, drawn from the `qrcode` 1.5.4 module matrix) with the same text to copy. `/connect/phone` is the page the phone app opens in the system browser: it names the device and library the app asked for and its one "Connect this iPhone" button posts `POST /curation/account/devices/connect` and opens the address the server serves. The forget question and connect help words are held in `phoneWords.ts` until the server serves them; the step-up dialog of the sign-in screens is not mounted yet, so a refusal shows its served sentence.
- Library settings has a "Search" section after "Titles": a checkbox for each language search can understand besides English (the codes come from `search_language_options`, their names from `Intl.DisplayNames`) and a choice of what may translate the words a search leaves (`search_translation`: do not translate, on this computer only, also a model elsewhere sent text only; the three labels are fixed in the frontend, beside the titles choice). The help line says that a name, place or date the search recognised is not sent, other words are sent as typed, and a hosted model gets text only.
- The photo viewer has a "What is this?" button (in the More menu on a phone) when the library offers the look-up (`lookup_available` in the settings; absent otherwise; a 360 photo has it too). A press starts the look-up (`POST {L}/photos/{image_id}/lookup`) and a panel reads it (`GET {L}/photos/{image_id}/lookup/{job_id}`): a busy state, then the served answer, the model's name and the served caveat word for word; a failed or unavailable look-up shows the served sentence, "Ask again" asks once more, Escape closes the panel and returns focus. The answer is never saved and the panel offers no way to. The backend routes are not merged yet, so the two are listed as pending in the endpoint catalog test.
- Search understands a sentence: Enter on words (`GET {L}/search/understand`) shows, under the box, one chip per thing found (a person, a place, dates, a camera, an album, a keyword, an object, a meaning, or an advanced rule) with its served label and icon and a remove button, then "Also searching for: ..." for the words left over and the served note when nothing was understood. Taking a chip out (the button, or Delete or Backspace on it) searches again without it and its words go back to the words; a chip with other readings has a menu to choose one; an advanced rule chip opens the grouped-filter builder. `drop`, `pick` and `ask` are in the address. When the served `questions` setting is not `off`, "Ask in your own words" sends the box to the model (`POST {L}/search/ask`, read on `GET {L}/search/ask/{job_id}`): a busy state, then the same chips with the model's marked. A sentence that cannot be read is searched as typed with the server's sentence.
- A 360 photo (`panorama: "equirectangular"` on the photo) opens in the viewer as a sphere to look around in: drag or the arrow buttons turn it, the wheel or the plus and minus zoom, a button goes full screen (Photo Sphere Viewer 5.15.1, `PanoramaView.svelte`). A picture that cannot be shown as a sphere is shown flat. The detail's `motion_note` (why a motion photo's clip was not taken out) is served and not drawn yet.
- The stack answers (`GET {L}/stacks`, `GET {L}/stacks/{group_id}`) carry `reason` (`near_copy` or `edited_copy`) and the served `reason_label`; an edit stacked with its original has the original on top. The stack screens do not show the label yet.
- The audit has views of the folders, the timeline zoom levels, the new filters and chips, the presets, the map's "Show these photos", the command palette and the shortcut sheet (`e2e/audit/browse_views.py`), and a "Coming in a later update" view for each chapter 9 route whose screen is not built yet.
- A command palette (Ctrl+K, Cmd+K, or the Commands button above the sidebar) lists every library screen and every served rule preset ("New smart album: Large files"); typing narrows it, the arrows move, Enter goes, Escape closes and returns the focus. `?` shows the keyboard shortcuts (the app's shortcut sheet, which now lists the timeline zoom keys and the palette).
- A photo with a clip (`motion_url`) plays it, muted, after the pointer has rested on its tile for 300 ms; never for a finger, never when less motion is asked for. The Places map has "Show these photos": it opens the Photos timeline narrowed to the map area on screen (`bbox`) and the dates the address names (`from`, `to`).
- New smart album starts from the served presets (`GET {L}/rules/presets`): a chip per preset fills the rule, and the name when it is empty. Search has "Save this search" (`POST {L}/search/save`, with Undo that removes the saved search), a Colour filter (the served colours with their swatches and the served sentence about photos with no colours yet), a file-size range typed in megabytes, and a Grouped filter built with the rule builder in a dialog; each shows as a chip and is in the address. A filter whose backend part is not turned on shows the server's own sentence.
- Library settings hands each mounted section (`TidySettings`, `PeopleSettings`) the page's own `settings`, its one `apply` writer and `busy` (`SettingsSectionProps`, `components/library/settings/sectionProps.ts`), so a write from a section and the page's next write share one revision instead of the second one answering 409.
- The timeline zooms: a Years, Months and Days control beside the title groups the photos by the served bucket size (`granularity`), the keys plus and minus and a pinch (two fingers, or a trackpad pinch) do the same, the level is in the address (`zoom`), and the photo that was on screen stays in view through `GET {L}/timeline/locate`. "Select month" on a bucket reads "Select year" or "Select day" at the other levels.
- Folders (`/library/folders`): the library's folders one level at a time with the served photo count ("10,000+" when capped, "—" when it timed out), the served sentence and note, a trail back, "Show more folders", and "Show photos" on each folder, which opens Photos narrowed by `folder`. Photos shows every applied filter as a chip (folder, colour, file size, dates, a grouped filter, and the object classes it always showed) and the address carries them (`folder`, `colour`, `size_min`, `size_max`, `from`, `to`, `bbox`, `rule`).
- Rules (`/library/rules`): the rules that act on photos by themselves, each with its name, on or off, trigger and actions; a rule is made or edited in the rule builder (name, when it looks at a photo, which photos, what it does from the closed list of actions, the server's count of photos it would act on before saving), turned off or on at once with Undo, deleted after one question, and opened to see what it did, with an Undo for each run. Imports (`/library/imports`): the items earlier imports brought in, with the server's own sentence and a long-list count. Both have loading, empty and failed states.
- The photo selection bar's More menu has Download as zip: a dialog on the selection with the location choice (Keep, Blur or Remove the place, never more than the library's location policy allows), a sidecar switch, and the zip's served status (state, photos written, size, expiry) ending in a download link. Starting is pressed once; a refusal is shown in the server's words.
- Download as zip takes its words from the server: the location choices (with the ones the library's location policy does not allow shown off and the reason), the size of the zip before it starts (`POST {L}/exports/zip/estimate`, decimal sizes) and any refusal; one zip is made of the whole selection, and the status sentence names its size. The frontend list of choices (`zipChoices.ts`) is gone.
- Library settings has a Quarantine section (move a folder original aside instead of leaving it when the trash is emptied, with the served sentence and refusal, and the days before a moved file is ready for you to delete) and a Readable folder tree section (the switch, the folder layout, the served links and waiting counts, and Build the tree now). Each switch applies at once with Undo.
- Clean up (`/library/cleanup`): one card per served category (files that repeat a photo, near copies, screenshots and receipts, blurry photos, large videos) with its count ("10,000+" when capped, "many" when not counted), its bytes, what emptying the trash frees and, apart, what is only moved aside and still takes room, the served sentence, and a way into its list in Photos or the files list with Copy list. "Keep the best" counts first with a served dry run, merges once and offers Undo. The moved-aside originals are listed below with their served state ("ready for you to delete"), the served refusals and a Restore with Undo. It has loading, empty, failed and many states.
- Library settings has a Faces section (the per-library switch for finding faces and grouping them into people) and a Face names in files section (read the names of people from photo files; write them into exported files), each switch applying at once with Undo and the server's own refusal. The two sections read and write the settings on their own, each write against the revision read just before it.
- The photo viewer has an "Add a face" button (in the More menu on a phone) for a face the detector missed: a drag draws a box on the photo, or the arrow keys move it, Shift with the arrows resizes it, Enter names it and Escape stops. "Who is this?" gives the face to a person already named (the served list, paged) or to a new name (`POST {L}/photos/{image_id}/faces`); the served sentence says when the face has no match data, the face appears at once and Undo takes it away.
- The photo viewer has a "Select text" button (in the More menu on a phone) for a photo whose detail says it has text (`has_text_lines`): the lines the server read (`GET {L}/photos/{image_id}/text`) are laid over the picture as transparent, selectable text on their served boxes, as text and never as markup. The mouse selects them; Arrow Up and Down move between the lines, Space picks one, Ctrl+C copies the picked lines (or the active one) and a toast says how many lines were copied. The layer has its loading, empty and failed states.
- While face recognition is off the people screens say so in the server's own sentence (the `faces_off` refusal) and offer "Turn it on in the settings" (only when the library can: the served `faces_available`) and "Remove faces found so far": a dry run counts the faces and photos, one confirmation sends the count back (`POST {L}/people/purge`), and the server's sentence about models shows when copies are kept. The same button is under the Faces switch in the settings while recognition is off. The banner's "25 faces to review" has a "Review these faces" link to the review of the person the server names (`review_person_id`).
- People: a pinned person is first in the list and says "Pinned"; the selection bar pins and unpins people and a person's menu has "Pin to the top" / "Unpin", each with Undo and the server's own refusal when it limits pinned people. A banner under the grouping line states what waits (`GET {L}/people/review_counts`): faces to review and people to name, as the server counted them (a capped count has a plus, an unfinished one says "many"), with one press to show the unnamed people.
- The Server screens are built on served data. Health lists the nightly check's findings grouped by kind with the served sentences, the last run's time and whether it stopped at its limit, Run now, Dismiss with Undo and Show dismissed and fixed. Jobs shows one row per served queue (counts, paused or not, Pause with Undo and Resume), failed jobs with Retry, Clear failed after the served count, and Run again per stage for the photos that miss it or for all, with the served count. Statistics shows the snapshot with its time, a heatmap of photos added per day and photos per year, and Refresh. What leaves this host lists every served outbound entry with its state and where it is changed.
- The library sidebar lists Folders (Library), Clean up, Imports and Rules (Utilities) and a new Server group with Health, Jobs, Statistics and What leaves this host; each opens its own route, which says the screen is not built yet until its lane lands. Library settings mounts two empty section components for the Quarantine, Readable folder tree, Faces and Face regions in files sections.
- The memory editor can add photos (Add photos lists the served candidates of the memory's days, paged by the served cursor, a utility photo carries the served mark) and take a photo out of the memory (Remove from memory on each photo of the play order); both offer Undo, and both wait until the slideshow's own changes are saved.
- A memory page has Finish now for a memory that is still collecting, Refresh with N new photos for a saved one (a job; the button is busy until it ends, then the page reads the memory again), the reason it is shown today, a note box (saved with the memory's revision) and a Facts block of served label and value pairs whose people and places link to their screens.
- Memories can be narrowed by kind (a chip per served kind with its count, sent as `kind`), memories that are still collecting photos are their own group (`stage=draft`), and a memory card shows "Still collecting" and the served count of new photos.
- Photos opens with a Today card (`GET {L}/today`): up to three memories each with the served reason it is shown, the day's photos from earlier years, today's birthdays, at most two album suggestions with Make album and Not now, and a line for a memory that is still collecting. It has a loading skeleton, a served empty sentence with one next step and a failed state with Retry; it can be folded, and the fold is kept for the tab. Opening a memory from it tells the server (`POST {L}/memories/{memory_id}/opened`).
- A note box (`NoteBox`): a labelled text area for a person's note that saves when the field is left or on Ctrl+Enter, shows the count near the 2,000-character limit and the served refusal, and offers Undo after a save. Memories and events use it.
- A named person's page offers "Add birth date" (day, month, optional year); the dialog shows the server's own sentence when it refuses a date and offers "Remove birth date". The page shows the date with the served age, and the photo viewer shows the served age beside a name ("Ana, 3"). These read the new `birth_date` and `age_years` fields; until the generated contract carries them they are typed in `$lib/library/wireStage0`.
- Library settings has a Time zone field (a searchable list of the served options; "Decides when a day starts for memories") and a "Memories that learn" section (`GET`/`PATCH {L}/memories_ranking`): the served state word, reason and numbers, "Turn on" only when the state is offered and "Reset" when it is on.
- Search lists a "Collections" section above the photos (the served kind word, title and the matching line of a note), each a link to the event, trip, album or memory.
- The photo viewer reports the photos opened (`POST {L}/photos/viewed`, `$lib/library/viewBeacon`): at most 200 ids in a post, at most one post every 10 seconds, and what is left when the page hides.
- `VlmHealth.summary`: the served one-sentence state of the VLM (`GET /health`), for the screens that explain it.
- The kit has a `touch:` variant (a phone, or a tablet at any width: `(pointer: coarse), (width < 48rem)`), and the 44 px finger targets of buttons, selects, inputs, menu items, tabs, the segmented switch, the settings sidebar, the top bar, the breadcrumb, the project list and the drawer links now apply on a tablet as well as a phone.
- `.auto-grid` (app.css): a grid that adds columns as the room grows and never stretches a card past 24rem. `max-w-page-wide` (1920 px) is the widest a page body gets: `PageShell width="full"` stops there, and a page description stops at 65 characters, so a 2560 px screen shows margins instead of edge-to-edge lines.
- The audit collectors take `--widths` (default 360, 430, 768, 1024, 1440, 1920 and 2560 px); the page may not scroll sideways at any of them and a button, select or input under 44 px fails on a phone or tablet.
- A `Disclosure` component (`ui/Disclosure.svelte`): a show/hide section whose heading carries a Lucide chevron instead of the browser's triangle marker. All plain `<details>` sections now use it.
- `Button` takes `disabledReason`: a disabled button with a reason stays focusable and hoverable and shows the reason as its tooltip and accessible description. The Save bar, config Save and Discard, Run test, Settings Save and Clear, Compute, Run comparison, combine Start, ingest Start, endpoint Create, Export and Undo, the photo viewer's zoom and arrows, and the editor's Undo and Redo use it.
- `DataTable` takes `serverSort` for a list the server orders: the rows render as given, the caller says which headers are buttons, a header click calls `onSort`, and `aria-sort` follows the order the caller applied. The export class table uses it again, so a header click asks `GET /stats/classes?sort=` for the order and no longer sorts the loaded rows in the browser.
- `DataTable` columns take `numeric` (right-aligned tabular figures, replaces `align: 'right'`) and `full(row)` (a cell cut with an ellipsis that keeps its full text as a tooltip).
- `DataTable` columns take `acts`: a table with an acts column stacks below md (one block per row, each cell labelled by its column) so no row act sits off the edge of a phone; `rowTestId` puts a test id on each row; the frame and its wrapper may shrink to their column (`min-w-0`); a stacked table has no height cap on a phone.
- `$lib/format/date` has one date style: `formatDay`, `formatDayRange` and `formatInstant` follow the person's locale through `Intl.DateTimeFormat`.
- A long press on a photo starts a selection on a touch screen (`$lib/actions/longPress`).
- The event page shows the event's photos in the library grid (`GET {L}/events/{event_id}/photos`); a press opens the viewer with the event as its list. Things tiles show the photo that matches the thing best (`cover_url`); exclusion rows for people show the person's face (`cover_url`) and the exclusion review shows the face found in the photo (`face_url`) with a plain sentence for each kind of evidence.

- Library settings has a Search model row (`GET {L}/encoder`, `POST {L}/encoder/re_embed`): the model the library's photos were embedded with, a state chip, the served sentence, and a Re-embed button when a switch is needed or the last re-embed failed. While a re-embed runs the row shows `done / total` and reads the status every five seconds, only then. A refused start shows the served message; "old vectors still being cleared" adds "Try again shortly". Search and Things, when the server answers `encoder_mismatch`, show its message with a link to this row.
- The generated library wire types (`contracts/ts/libraryWire.ts`) gain the chapter 8 models (today, calendar albums, notes, birth dates, ranking) and the new fields of events, memories, settings, calendar sources, people and smart albums. No screen uses them yet.
- Calendars lists Album suggestions (`GET {L}/calendar/albums`): each with its calendar entry, dates, photo count and cover, "Make album", "Not now" and "Show more". It has a loading skeleton, an empty state and a failed state with Retry. A count the server could not finish in time reads "— photos" (on Calendars and on Today), never "0 photos".
- Each calendar that is on has two switches with their limits (a switch starts at the default limit the server serves), "Save albums for me" (photos at least) and "Accept matches for me" (score at least), each with one line saying what will happen without asking; a limit field appears when a switch is on and nothing is written until the limit is saved. A trust offer shows as a banner with the served sentence and "Turn this calendar off" or "Accept its matches for me". The offer has "Not now": the answer is stored (`trust_offer_dismissed` in the same patch), the banner goes and the message offers Undo.
- A calendar album has "Add photos": the photos of the entry's window the album does not hold (a utility photo or one taken out, each with its served mark), paged with "Show more photos"; adding offers Undo. The memory and album dialogs are one shared picker (`PhotoPickDialog`).
- "Take out of album" on a calendar album now offers Undo: the take-out is a recorded operation and Undo puts the photos back as they were.
- An event matched with a calendar entry offers "Make an album" for that entry (the matched entry's id now comes with the event); the message says what was made and offers Open.
- A calendar match row says who decided it, in the words the server serves for the code (`labels.decided_by` of the accounts answer: "Accepted automatically" or "Decided by you") and has "Make an album", which makes the album of its calendar entry (`POST {L}/calendar/albums`). The matching reasons, including the new "Named in the title", are shown as served.
- A calendar album opens in the smart album page with the entry it follows, how many photos you added and took out (the served counts), a mode picker ("Follow the entry" or "Never take photos out", one line of help each, with Undo) and "Take out of album" on selected photos. It has no Edit rule: its rule comes from the entry. The Smart albums list names it "Calendar album". Adding photos to it from the selection bar is not built: the album page lists only photos already in it.
- An event page has a note box ("Your note", saved with the event revision, Undo after a save) and, when the entry has a description the server offers, "Use the entry's description" with the text shown. Making an album from the event page is not built: the served calendar match carries no entry id.

### Fixed

- Emptying the trash counts the videos in it again: the confirmation names them (`3 photos, 1 video and 2 GPS tracks`) and sends them in the confirmed count, which the server checks (a video waits among the photos, but its count is served apart).
- On a phone the Commands button is an icon beside the Library section select, so the sidebar above the grid is one row again (it had grown to two rows when the button was added); the button keeps its name for a screen reader and its 44 px target.
- A question that errors or runs out of time shows its error ("The question did not finish", the served sentence, Retry) and no results, instead of searching the words as typed as if that answered it; turning the "Ask in your own words" switch off then searches the words as typed. The switch follows the address: `ask=1` turns it on and it is off again when `ask` leaves the address (Back, Clear the search, a chip taken out).
- The words the server will serve once its routes exist (the look-up's busy, "did not finish" and "taking too long" lines and "Ask again"; the question's busy lines and "taking too long") are held in one module, `lib/library/pendingWords.ts`, each marked with the lane that owes it (L-J2, L-Q2); a test fails when any other file holds a copy.
- The "What is this?" panel always ends: a look-up still running after the bounded read (180 reads), or a read that fails, shows "The look-up did not finish" with the served error (or the pending "taking too long" sentence) and a Retry, instead of staying on "Looking at this photo"; "did not start" is only for a start that was refused; closing the panel stops the read at once. The panel's fixed words are in `lib/library/pendingWords.ts`.
- Closing the birth date dialog returns focus to its "Add birth date" button; stopping a face drawing (Cancel, or closing "Who is this?") returns focus to "Add a face" (the More menu on a phone). The "Who is this?" list of people no longer squeezes its rows when it scrolls, and the People screen asks for the review counts only after its list has loaded, so a refused list shows no failed request.
- The create-project dialog that the library switch opens on the Projects screen (`?create=`) returns focus to that screen's "New project" button when it closes, instead of dropping it on the page.
- Sizes are counted in thousands everywhere (1 MB is 1,000,000 bytes): every size a screen writes (`formatBytes`: clean-up cards, zip status, file facts, statistics, the combine and bulk previews, the project delete list, memory renders, the file-size chip) and the file-size filter box now agree with the sizes the server writes in its sentences, where a 3 GB card used to read 2.8 GB. A size that rounds to 1000.0 of a unit reads as 1.0 of the next.
- When the Projects page opens its create dialog from the space switch link (`/projects?create=<kind>`), closing it with Escape puts focus on "New project" instead of dropping it to the page; the page has no top bar to return to.
- The memory editor no longer squeezes its photo rows: below 1280 px it sits under the preview, and a photo's caption wraps to two lines (full text as tooltip) instead of being cut to a few letters.
- A GPS track card cut its title with an ellipsis but its tooltip held the file name, so the full title could not be read (UX rule 6.2); the tooltip now carries the whole title.
- The audit collectors (`controls.json`, `presses.json`, `words.json`) write their file after every view state, replaced in one step, so a run that times out keeps the states it finished (a 4 hour press run lost 464 clean states). With `--jobs N` each worker keeps `<name>.share-<first view>.json` until the run is whole.
- The focus-ring check of the controls audit no longer picks a control the keyboard cannot reach (`visibility: hidden` or inside `inert`) as a main act. Tabs keep their strip inert beside the select that replaces it under 768 px, so the trash view at 360 px was reported as "About Cropwright: focus ring not visible" twice; the controls it should have named have a ring.
- `DataTable` takes `stackUntil` (`4xl` by default, or `7xl`): the container width from which a stacked table is a table again. The model choices and Local model tables use `7xl`: their columns need about 1,400 px and still clipped in a 926 px pane at 1440.
- The Workspace title is visible on a phone too (it was hidden under 768 px): it takes a line above the one row of view, filter, queue, AI and details controls. The bar's heading is `sr-only`, as in every view, and the visible title is plain text, so the page-title rule (one `PageHeader` h1) holds.
- `Tabs` (route and in-page) become a select under 768 px when the tabs do not all fit, so a tab is never drawn cut mid-word (Ingest at 360 px cut "Import dataset" to "Imp"); the strip stays in the page, inert, and returns when the room does.
- The "All model choices" table, the Local model table and the Camera table of Library metadata stack on a narrow pane (one labelled block per row) instead of clipping or scrolling sideways; a stacked `DataTable` cuts a `full` cell with an ellipsis only where it is a table again.
- Settings, Models and VLM: "Serving:" names the model by its served `model_label` instead of the alias and the catalog id (`VlmLocalServed.model_label`).
- The Export screen prints why Export is off once: on a screen without hover the reason sits under the button and the amber list is left out, and "Nothing to download until a training set has been exported" stays in the button's row instead of below the item filter.
- Culling no longer reads "0+ suggested picks": the cap marker shows only on a count the server marks as capped (`counts.pick_capped`, `counts.reject_capped`, never on a zero).
- Controls under 44 px on a touch screen now use the kit's `touch:` sizes: the editor toolbar, Objects bar and back link, the CropCard hover buttons, the projects and combine screens, sortable headers, the config list links and the review inputs. The reason a disabled button gives, drawn on a touch screen, takes its own line below a row of buttons instead of sitting beside one (`:has(> .btn-reason)` wraps the row). The image editor lays out by its own width (`@container`, `@3xl:`): at 768 px its objects list sits beside the photo and the tool rail is 44 px wide.
- The dashboard draws "Cluster items" once: when the stepper's current step is clustering, the Clusters card no longer repeats it as a second button in another style (`ClusterRunPanel` `hideStart`).
- On a phone the library's section select is one 44 px row with its label beside it, not a label above it, so less of the screen is pinned above the photos (`SidebarNav` `inlineLabel`).
- The config editors (region profiles, open vocabulary, ingest profiles, prompt packs, new endpoint, VLM endpoint, presets) put their Save column beside the form from 56rem of the editor's own width (a container query), not of the window, so a 768 px window no longer squeezes the form; the two inputs of a field pair in the open-vocabulary target card sit on one line.
- A table that scrolls up and down says how many of its rows are in view ("11 of 41 rows in view, scroll for the rest", then "All 41 rows"); the coverage table no longer carries its own "scroll for the rest" sentence.
- The VLM state on the models settings page is the one served sentence (`VlmHealth.summary`), not fragments the page joined.
- A VLM endpoint's editor says "Active in projects: Alpha, Beta" instead of one bare slug chip per project; the preset list heading names the kind ("All serving profiles") instead of "Documents"; the class picker tooltip no longer cites `trainable_gap`; the dataset import report says "Unlabelled".
- The models page names what kind of service a card is in words (`kind_label`: "Model server") instead of `triton`, its status pill keeps the served capitalisation ("Not set up"), and its counters read "Requests served" and "Batches run".
- The ingest-policy cost preview names each class by its served display name ("Cell phone"), not its id.
- `DataTable` stacks on the width of its own container (`@container`, `@max-4xl:`; Tailwind v4 container queries), not on the window: a library pane beside the sidebar is 544 px at a 768 px window and now stacks too. Every cell of a stacked row is labelled by its column except an `acts` column; a table whose count cells are buttons (the train cohorts) passes `stack` instead of flagging them `acts`. The edge cue of a sideways-scrolling table is a stronger fade with a chevron.
- On a touch screen a disabled button with a `disabledReason` also prints the reason as a caption (`.btn-reason`, `(hover: none)`), so a finger sees why; disclosure headings, checkbox and switch rows, `.link-meta` links, a chip's remove button, the tab strip's scroll chevrons and MapLibre's zoom and attribution buttons are 44 px targets.
- A long breadcrumb ends in an ellipsis instead of being cut mid-word (the text is in an inner block span; `text-overflow` does not render on an inline-flex box).
- `PageHeader` takes `back`: one back link above the title that names where it goes ("Settings", "Region profiles"); the settings list pages and the config editor pages use it instead of "Back to settings", "All models" and the like.
- The info button of an id (`CopyId`) stays on the line of the label it follows; the Models cards keep it beside the title.
- The preset editor's Fields list is a `ScrollRegion` (edge fade) and says how many fields it holds.
- The editor's object rows are one choice in a group: the chosen row says it is pressed (`aria-pressed`) inside a named group, so pressing it again is the documented no-op, not a dead control.
- The ingest policy's cost preview is a `DataTable` (sortable, stacked on a narrow pane) instead of a raw table.
- Export: the class table says so when no class has a checked object instead of drawing a header over no rows; the reasons Export is blocked come first, directly under the button; "Nothing to download" sits with "Last export" instead of across the button row; the validated-ratio banner links to the Workspace where labels are checked; Ignore and Restore all matching say why they are off; people-facing words read "objects" (not "crops") and "labelled" and "labelling" (British, like the rest of the product).
- Train has one Refresh (it re-reads the cohorts too) and Past runs does not point at a form that is not there.
- The Workspace view bar shows its title from tablet width up (on a phone the view select is the one row and names the view), and Details stays beside AI labelling instead of wrapping onto its own row.
- Keyboard shortcuts: the label column is 40 percent and the tables stop at 56rem so a label and its keys stay together on a wide screen; on a phone a row is a block (label above its keys) instead of three stacked fragments; the jump links are chips; the key chip's remove button sits flush in the chip.
- `Segmented` is as wide as its options inside a column (the privacy switch no longer runs edge to edge); the settings default rows use one select width so Save and Clear line up; config description inputs share the other inputs' width; the template Clone buttons are all secondary (one was filled by position).
- The memory page's start button is named by its visible text ("Play preview", WCAG 2.5.3).
- On a touch screen the Workspace view tabs, the train model-size and profile buttons, Unload and the dashboard step links are 44 px targets; the dashboard names the duplicates link by the screen it opens.
- The embedding space tables keep every column in view at 1440 px with the size shown as "1,024 numbers" (the Actions column may shrink and wrap), and the stubbed tests of the classes page use the served display names.
- Classes (the column, the merge dialog, the new-class proposals and their confirmations) and the cohort descriptions say "objects" instead of "items" and "crops".
- "Needs labelling" (cohorts) and "No VLM labelling runs for this project" use the product's British spelling.
- Open vocabulary numbers its targets from 1 ("Target 1: blue widget", not "#0 blue widget"), and a prompt-pack field the editor cannot edit says so without naming its internal kind.
- The active-config panel, the endpoints table, the local-model table, the embedding space tables and a profile field's default say a thing by its served words (display name, model label, size with its unit, the choice's label) instead of its id.
- Classes (the table, the merge dialog, deprecated classes, new-class proposals) and Quality (the coverage table and the check chips) show a class by its served `display_name`; the copy button on a class row copies the class id instead of an internal number.
- System status shows the rows the API serves, one word for a healthy service ("OK", not "Online" for two rows and "OK" for seven); `systemRows.ts` no longer builds the API and VLM rows.
- The top bar is 48 px high again on a screen with a mouse (the `min-h-12` that came with the 44 px finger targets let the 48 px nav items plus the 1 px border make it 49 px); on a touch screen it is at least 48 px.
- Embedding spaces: every column of the three tables shows in full at 1440 and 2560 px (the long Space and Encoder columns wrap, the row's acts wrap, the ready day is one served-style date with its time in a tooltip, the documents column is headed "Vectors" with an explaining tooltip). An unavailable encoder's reason starts with a capital (`availability_words`).
- The audit collectors take a per-state `refusals` (statuses the stub answers on purpose, e.g. the stale-freeze view's 409): a request answered with one is not a failed request, any other status still is. No blanket 4xx allowance.
- A VLM endpoint's title row no longer prints the endpoint id as its source ("env env"): the source word is the served one or absent.
- Models: the class-mapping lines read as sentences ("4 classes match classes in this project") and the list opener says what it opens ("Show the 2 classes this project does not have").
- Embedding spaces: a space with no document count says why (`docs_with_vector_note`: "Not built yet") and an encoder with no smaller sizes says so (`smaller_sizes_label`: "None, one size only") instead of a bare dash.
- The editor's object rows are told apart: each row reads the served `row_name` ("person 1", "person 2" when a photo holds several with one label) instead of the same label on every row.
- On a phone the project menu spans the top bar (it made the page 408 px wide at 360 px); the detector label of a region's provenance and the cluster badge carry their full words as a tooltip when cut.
- Bake-off: the list of previous runs stacks above the selected run's results below 768 px instead of squeezing both side by side.
- Classes has a one-line description; the Privacy tab of Text on objects titles its section for what it sets and lists its two state lines as a labelled list.
- Every button is at least 44 px wide on a touch screen (a one-word button such as Up, Add or Edit was 24-40 px); the Workspace view bar wraps on a phone when the AI labeling chip shows a loop status instead of scrolling the page sideways; a prompt pack's map rows wrap; cut provenance words have a tooltip.
- Train: the page's Refresh and the cohorts' Refresh both carry the refresh icon and say what they refresh ("Refresh page", "Refresh counts"); Past runs shows its "0 / 0" count only when there are runs.
- Config editors: the active-state lines read "No VLM runs for this project", "Region detection is off" and "No open-vocabulary set is active" instead of starting with "off:" or "None:"; a new-preset list that is empty shows only its empty state (one New button, no table headers over it) and no longer repeats the scope chip the settings header already shows; the region profile editor drops the six "N advanced fields hidden" lines (the checkbox carries the count); Show impact says what it shows; a cut description shows in full as a tooltip; the VLM select of a test run has its label above it like the other fields.
- Settings on a tablet: the sidebar becomes the sections select below 1024 px (`SidebarNav` takes `collapseBelow`), so a table has the width of the page at 768 px; a `DataTable` shows its right-edge fade at every width, not only below 768 px. General has a one-line description, Ingest policy and Embedding spaces carry theirs in the page header (no gap under the title), and Ingest policy no longer prints the revision number beside Save.
- Data quality: Accuracy audit and Label history drop the heading that repeated their tab and share the Refresh button of Ready to train (with its icon); an empty Label history offers Start labelling; the history intro is no wider than a readable line; one spelling ("labelled") across the audit and the VLM scope words.
- On a phone the Workspace's Details button is 44 px wide, and the Groups cards on Text on objects are 44 px high on any touch screen.
- The model cards keep the status, kind and active chips together on the right of the card's title instead of wrapping under it on a phone; the links in a card are 44 px tall on a touch screen.
- The dashboard's Class balance legend shows a colour swatch beside each number range ("500 or more", "20 to 499", "under 20") instead of colour words, and is left out when the card has no bars; the Clusters card no longer stretches to the height of the Data quality card beside it.
- Keyboard settings names the arrow keys ("Left arrow", "Shift+Up arrow") in the key chips and in the names of their buttons instead of printing a glyph, and its search box has a visible label.
- A config field with no default no longer prints a "default: —" line under it (the region profile, open-vocab and VLM endpoint forms); a range alone still shows.
- Keyboard settings heads each group by its served name (`groups` in the keymap document: "Previous item", "Move the box") instead of its raw id, and the Next steps card links the screen a served sentence names ("Check machine labels") through the step's `detail_link`.
- A dialog never grows past the screen: it scrolls inside itself (`.modal-panel`) instead of running off a short phone, and a picker dialog sits near the top on a phone instead of 96 px down.
- The top bar on a phone shows the project name instead of cutting it to one letter (the kind chip is left out below 640 px; the switch in the drawer and the button's name still say it), and the top bar fits a 768 px tablet with its 44 px targets.
- A read-only VLM endpoint lists its settings as a description list, so screen readers pair each label with its value (axe dlitem).
- The VLM endpoint row buttons (Activate here, Test connection) name the endpoint after their visible words, so speech input and screen readers agree (axe label-content-name-mismatch).

- A preset's editor names its last breadcrumb by the preset's name in words ("Strict"), as its title does, instead of the id in the address.
- Calendars: the primary button is the act that works (Add an ICS calendar while Google sign-in is not set up), and Add uses the plus icon.
- On a phone the Music rows stack as labelled blocks (DataTable `acts`), so Delete is on screen instead of off the right edge.
- Cut text in the library keeps its words: the search placeholder fits at 430 px, event titles wrap to two lines, and the metadata Camera column ends with one ellipsis and the full name as a tooltip.
- Dates read one way: the viewer time follows the locale clock like every other screen (12-hour in en-US), and an event title without a place is "Saturday, June 13, 2026", month first like the dates beside it.
- The photo viewer no longer prints the internal folder under the file name; it is in the file name tooltip.
- Albums with only Favourites says "You have not made an album yet" instead of "No albums yet" under a Favourites card.
- "Hide low-quality photos" is one setting in one set of words on Library settings and the culling screen (no "blur limit"), and the things status says "may be less exact" instead of "use the general limit".
- A track is titled by the server (`title`: "GPS track" or "Track from a video") on its page and in the tracks list, not by its file name; the file name stays as a tooltip in the list.
- Repeated row buttons in the library say which row they act on: the exclusion rule link and review link name the person or class and the counts, each keyword's edit menu is "Edit <keyword>" (an ellipsis button with that tooltip), and a stack photo's button reads "Make this the top, photo 2 of 3".
- On a phone the Music table cuts a long track or artist on one line (full text as a tooltip) instead of wrapping it over five lines, and the exclusion rule's "Earlier runs" dates stay on one line.
- The library sidebar counts the photos the grid shows (near-copies in a stack count once), and a Favourites or Albums entry with nothing in it shows no "0" badge.
- The prompt-pack, open-vocabulary and region-profile lists use the shared table with each row's Clone, Open and Delete named after the row, names shown by their display name, and one primary act (New set; Clone a template).
- The scorer coverage list shows each score by name in the shared table, without the stored field names or the `/train` path; the ingest policy asks "Which detections get a vector" with plain options; the export page offers its downloads only when there is an export, with plain names, and its Export button on its own row.
- A segmenter that is not set up, or does not answer, says what to do next in one notice on the open-vocabulary pages and the region-profile editor, and the check-prompt button is disabled with that reason.
- The breadcrumb of a settings page no longer shows `vlm`, `presets` or a raw slug: Models and VLM, New endpoint and the endpoint's or document's display name. The nav group that holds Export, Train, Bake-off and Models is called Training.
- The training page no longer says "run /export first" twice; a prompt-pack field lists the steps that use it as text instead of a second info icon; the bake-off summary line is in words.
- A class, detector, prompt pack, VLM endpoint, embedding space or encoder is shown by the display name the server serves, with its id behind the small info button; the workspace class list, the library search filters, the training cohorts, the export class table and the training-set rows no longer show `dining_table` or `yolov11_small_trt_end2end`.
- Model cards, the encoder list and the embedding spaces show status words the server serves ("Not set up", "Ready", "Building") instead of ids, and a card that is not working says what to do next, with a link when the step is a page of the app.
- The VLM endpoint list, the local-model list, the model-choices list and the embedding-space and encoder lists use the shared table: they scroll inside their own frame with a fade, numbers are right-aligned and a long source is cut with a tooltip. A read-only VLM endpoint shows its settings as words instead of disabled controls and never shows the key reference.
- The workspace class list counts are neutral grey: a count is not an error.
- The empty-export reason no longer reads as a double negative and is shown once; the export class table uses plain headers with a tooltip each.
- Workspace: the cryptic "AI" button reads "AI labeling" and has a tooltip saying what it opens.
- Accuracy audit: the sample form is a card of its own (not inside the dashed empty-state box, with centred labels), and its inputs are wide enough to show their whole placeholder.
- Projects: each row's Open and More buttons are named for the project, the search box has a visible "Find a project" label like Status and Sort by, and an image card's Details button is named for its photo.
- A focused tab keeps its ring inside the tab, so the tab strip no longer clips its top and bottom (the global focus rule reads `--focus-offset`; an `outline-offset` utility never beat it), and the Save bar is as wide as the content column with its text padded inside.
- Settings, Keyboard: a group heading names the act and where it applies (no longer repeated by its one row), a group on one page has no per-page list, the key chips of every table share one left edge, and a jump list links to each section.
- A box that scrolls on its own (`ScrollRegion`, the `DataTable` frame) fades the edge that has more beyond it (`.scroll-cue-y`), and the readiness coverage table says how many classes it lists.
- The class registry is a `DataTable`: at 430 px each class is one block (Validated, Items and the row menu all reachable, no sideways scroll); a zero Validated count is a neutral chip, not red; each row's menu is named for its class ("More actions for apple").
- The info button of an id (`CopyId`) is named by the id it shows ("Show Model id: yolo…"), so a column of them reads as different buttons to a screen reader; its tooltip is unchanged.
- The project switcher's button no longer repeats the kind chip beside the Library | Workspace switch from md up, so a long breadcrumb leaves room for the project name; the button's accessible name still says the kind ("Workspace default, switch project"), and the chip stays on a phone, where the switch is in the menu.
- A long breadcrumb no longer squeezes the top bar's project switcher below the 24 px touch target: the switcher keeps at least 6rem and, past two crumbs, the earlier ones collapse into one "Earlier breadcrumb items" menu (an ellipsis button, `Menu` with `triggerIcon`) so the parent and the current page stay whole. The ellipsis button carries its name and a tooltip on the button itself, and a crumb cut short shows its whole name as a tooltip.
- Every other fixed-height box that scrolls and holds nothing to tab to (JSON and prompt dumps, ingest and bake-off failure lists, the delete report, the shortcut confirm list) is a named, focusable `ScrollRegion`; a scan test keeps a bare scrolling `<pre>` out.
- The ingest policy's cost preview scrolls inside a box the keyboard could not reach (axe `scrollable-region-focusable`); it is a named, focusable region now (`ui/ScrollRegion.svelte`), and the axe page list has the page with a long preview.
- A failed network call says "The server could not be reached. Check the connection and try again." instead of the browser's "Failed to fetch".
- A long project name is cut short in the top bar instead of running under the breadcrumb.
- A card no longer grows to its widest table (`.surface` has `min-width: 0`), and table wrappers that scroll sideways show edge shadows (`.scroll-cue-x`).
- The tab focus ring is drawn inside the tab so the scrolling strip cannot clip it.
- Library screens say more plainly what they show: memory pages explain why they were made and what Suggested, Save and Dismiss do; on-this-day memories are dated by when the photos were taken and list the years; prompt memories are titled with the person's words; the same-person review falls back to the faces already grouped for the person and no longer offers a filled Yes with nothing to compare; the exclusion rule switch says "Leave these photos out"; culling shows plain reasons and "Keep the top, trash N other photos" carries its count; the metadata report no longer shows garbage serials; the sidebar photo total equals the grid total while low-quality photos are hidden.
- A photo uploaded straight to the bucket keeps its own name: the direct upload sends each file's identifier (the one the byte upload sends as `image_paths`) and the run's source with the finish, the library stores and answers that identifier, and `directUpload` no longer rewrites the answer's identifiers. A file the finish refuses shows one sentence (`$lib/ingest/directUploadCopy`, one for each served code) instead of the bare code twice; the code stays the Failed list's kind filter.
- The photo viewer no longer drops an arrow key pressed while the photo at the edge of the loaded window is still reading its own neighbours: the press waits for that read and, as presses queue, each steps on from the photo the one before it opened.
- The photo viewer's filmstrip fills its whole width: it holds as many tiles as fit (measured), with the open photo in the middle and the same number of neighbours each side, instead of seven tiles in the corner. At the first or last photo, empty slots keep the open tile centred. On a phone it holds fewer tiles, still centred.
- Settings, System status: the Disk space chip follows the served level (green OK, amber Low, red Critical) instead of showing OK while the detail says "low". A labelling model (VLM) that is not set up shows a neutral "Not set up" with a hint that it is needed only for labelling in projects; "Not reachable" stays for a configured endpoint that does not answer.
- The `touch:` variant is written in the block form, so Tailwind keeps both of its queries: the one-line form compiled to `(pointer: coarse)` only and the 44 px targets did not apply to a narrow window with a mouse.
- Library screens: every `max-md:` finger target is the `touch:` variant, so a tablet gets the 44 px targets a phone does.
- A photo's name carries its time ("Photo of June 14, 2019 at 6:22:05 PM in Lisbon"), so the tiles of one day, the "On this day" links and the select circles read as different photos (`alt` is served; a time of exactly midnight is a date with no clock and is not stated).
- "Show more" says how much of the list is on screen ("Showing 48 of 268 people") on People, a thing's photos, Culling and Keywords (`ShowMore`). Keywords shows 100 rows at a time and has no empty column before a keyword when none has keywords inside it.
- A smart album says what its rule matches ("Matches all of: Favourite is yes; Date taken is between Jun 1 – Aug 31, 2019"), also when no photo matches, and the empty state no longer offers Edit rule a second time. An album and a smart album have a back link to their lists.
- The Stacks cards no longer repeat "Top photo chosen automatically" on every card (only a top you chose is said) and no longer show the count twice. The cards of a stack's photos line their "Make this the top" buttons up.
- Culling: the choice beside the segmented control reads "Mark" and not "Apply" (it counts first), the page always has a line under its title, and the suggestions are two to a row on a phone.
- The event page shows its photo at the size it was made (no upscaled, blurred banner) and drops the Chapters list when the event is one stretch; the times of a day never wrap "PM" onto a line of its own.
- Exclusion rows explain their level chip ("Block") in a tooltip with the served words, and a person's rule page shows the face.
- The Recently added line says photos are grouped by the month they were taken, with the newest additions first inside it; the year rail has room from the screen edge and shows its years on a phone.
- Library settings: help lines are 12 px in the body-secondary colour, the picker reads "Choose a home place" until one is set and has a placeholder, and the page says which choices save at once and which have a Save button. The Search model row no longer says "the encoder of this install".
- The Calendars notice that Google sign-in is not set up is body-sized and info-coloured. A track says "altitude" and "speed" before its numbers.
- A photo with no text read yet says where the progress is shown (Ingest). The memory preview has a "Play preview" button over its first frame. The person page has its "All people" link above the title and the review page's back link is a button.
- Duplicates says what opening a group does.
- On a screen wider than 1920 px the photo grids (Photos, a person, a thing, Search and every list built on them) stay inside the same capped column as their title instead of running to the screen's edge.
- Library screens switch layout on the width of their pane, not of the window (Tailwind container queries): beside the 224 px sidebar a 768 px window leaves a 544 px pane, so a GPS track's map no longer shrinks to a 160 px column (the side panel goes under it), Stacks and Duplicates show three or four tiles instead of five 86 px squares, and Search keeps its facets in the Filters drawer until the pane is wide enough for a facet column.
- The memory's start button is named by the words it shows ("Play preview"), as WCAG 2.5.3 (Label in Name) asks.
- The photo viewer's information column sits beside the photo from 1024 px and opens as a drawer below that, so a tablet window is not half a photo.
- Albums with only Favourites says so in a line under the cards and offers New album in the header, instead of an empty state that said "You have not made an album yet" under a card. The smart album page has Edit rule as its one primary (with an icon) and Delete in the danger style. The exclusions switch reads "Leave these photos out" on the list and on the rule page.
- Library screens share one left edge inside the pane: a narrow page (a form, the exclusions list, settings) and a wide one (a photo grid) both start at the pane's left edge, so the title no longer jumps between neighbouring screens on a wide window; People uses the wide width for its grid.
- On a phone the pinned header of a photo list is the count alone; the help sentence under it took three lines of a 640 px window.
- The library's not-found page marks no sidebar entry current (every address under `/library/` belongs to Photos by prefix, so it highlighted Photos).
- Search facets show the first five values of each field with "Show N more" (and "The 12 most common of 36" when the server cut the list), so the facet column is no longer 2,300 px tall; the search box placeholder fits a 360 px phone.
- A track's chip says "GPX file" or "Video" as the server words it (the page no longer maps the source itself), the device chip is explained by a tooltip, and the title carries the track's day.
- Culling counts a page with more behind it as at least that many ("100+ suggested rejects"), its first button says "Mark the suggestions" (it counts before it marks, as its tooltip says), and a card's reasons are separated; the suggestion grid follows the pane's width.

### Changed

- prettier-plugin-svelte 4.2.0: element content goes on its own lines (Svelte 5 drops the whitespace at an element's start and end, so nothing renders differently) and an empty `{:catch}` is kept; every `.svelte` file is reformatted once. A detections chip renders its label and count as one text so the words do not depend on formatting.
- Dates follow the person's locale: the US-only month/day/year and the ISO UTC instants are gone (memory periods read "Nov 24 – 30, 2026", instants "Sep 24, 2026, 9:13 PM"). The stubbed suite fixes locale `en-US` and zone UTC.
- Every page has one content column width (7xl); `PageShell` has no `wide` option.
- Disabled buttons are one opaque flat look (label 5.2:1) instead of a faded variant; text fields and selects have a 3:1 outline (`--color-field-line`) and placeholders use `fg-3`.
- The photo and person select circles show only on hover, focus or while something is selected, never at rest on a touch screen; a face's open-photo icon keeps its touch exception.
- Empty states of label history, cluster-profile presets, the train page without a frozen export and an album list holding only Favourites use `EmptyState` with the one next step.
- Repeated row buttons (keyboard Change and remove, embedding-space acts, readiness Open links, VLM Switch) carry the row in their accessible name; the models page and embedding-space tables put raw ids behind `CopyId`.
- Workspace, Quality and Settings screens read in plain words: the object list says what the square colour means, class numbers and field names sit behind an info button, one word per act (Refresh, Test connection, Show advanced fields), plain names for where a default comes from, system, export and training checks served as sentences, settings scopes (All projects, Personal) that agree with their crumbs, one primary button per editor, capped long lists, a Use a recent crop choice in the test panels, and rows that stack cleanly at 430 px.
- The Ingest upload sends photos straight to the store's bucket when the served `upload.direct` is true (`$lib/ingest/directUpload`, same signature as `ingestUpload`, so the run controller, pause, resume, cancel, results and CSV are unchanged): the API signs the chunk (`POST {P}/uploads/direct`), the browser sends each file as one presigned POST or as `PUT` parts whose `ETag`s it keeps, then the API finishes and ingests (`POST {P}/uploads/direct/{id}/finish`). Every request to the bucket has its own time limit that grows with its size and is tried at most three times; a file the bucket refuses, or that the finish answer rejects, is a failed row, a bucket that blocks the browser says "the storage bucket refused the upload (CORS)", and a run abort stops sending at once. With `upload.direct` false the page calls `/ingest/upload` as before.
- The ingest config type (`IngestConfig.upload`) carries the served `direct` flag: true when `POST {API_PREFIX}/uploads/direct` signs uploads straight to the store's bucket. The resolved config exposes it as `uploadDirect`, and the sign and finish types are pinned to the contract by `ingestContract.test.ts`.
- The dev server, vitest and preview accept a `node_modules` that is a link to another checkout's install (the link's real path is allowed in `server.fs.allow`), so git worktrees share one install.
- The photo viewer reads the whole window of its filmstrip in one request (`reach` photos each side from `GET {L}/photos/{image_id}/neighbours`) instead of chaining about a dozen reads, which for a search re-encoded the words and re-ranked each time. Opening a photo is one read; widening the strip is one read; stepping to a photo inside the window is answered at once and reads one window to fill the side that ran out. Aborting stale reads, the context epoch, id-based clicks and the centring at the ends are unchanged.
- The permanent green "API OK" pill is gone from the top bar: a healthy API shows nothing. When the API cannot be reached or answers that it is down, a red link with the reason in its tooltip appears there, and an amber one when the inference server is unreachable (the deployment's `degraded` for a missing optional VLM is not a notice); it opens the new Settings section System status (`/settings/system`), which lists the API, the inference server and the VLM as the API serves them, with Check again. `healthNotice()` replaces `healthChip`. The dashboard's "API unavailable" banner no longer shows before the first poll settles. The page also lists the database, task queue, inference server, library store, models, faces and disk space, one row each, from the new `GET {API_PREFIX}/system/status` (the same readiness probes as `/ready`, always answered 200): a service that is down is a "Problem" row with the probe's words, while the top bar still shows a notice only when the API is unreachable or down or its inference server is unreachable.

### Fixed

- The GPU radios on `/train` are a named group ("GPUs", `role="radiogroup"`), so a screen reader announces what the choice is for.
- The "Open <workspace>" link at the end of "Send to project" preloads on tap, not on hover: it names another project, and a hover would bind that project in the background.
- Closing the photo viewer (browser Back or the close control) opened the grid at the top instead of where the person was. The grid now takes back to the photo, not to a pixel offset, because the timeline is laid out from month counts and its heights change as months load: it records the photo it opened (its month and where its tile stood), the viewer records the photo it shows as the person steps on, and the remounted grid scrolls to that photo (`$lib/library/gridAnchor`, `anchorScrollTop`, the `restore` prop of `PhotoGrid`; a photo stepped to has its month served by `GET /library/timeline/locate`). The record is in `sessionStorage` and is taken once, so a later visit opens at the top.
- The photo viewer's filmstrip showed photos that were not the open photo's neighbours, and a click could open another photo. Three causes, all in `PhotoViewerState` and its callers: a slow answer for an earlier photo replaced the photo opened after it; a neighbour answer read for another list (a filter changed under a read) was kept in the cache of the new one, so the strip skipped and repeated photos; and a list handed the viewer no filter at all, so an album, favourites, keyword or hidden list opened on the whole timeline. Every open now owns an abort signal and writes nothing once a later one began, the kept answers carry the epoch of their context, the filmstrip marks and re-centres on the clicked photo at once (`activeId`), and `LibraryPhotoList` puts its whole filter in the viewer's address (`$lib/library/viewerContext`).
- Search, an album, a person, the map pins and a track opened the viewer on the whole timeline, and Recently added on the taken order, so the filmstrip and the arrows walked another list than the one on screen. Every list now hands the viewer its own: a list the filter describes (Photos, an album, a person, a keyword, Hidden, a map area) is the `timeline` context with that filter, Recently added adds `order=added`, Search is `context=search` with its words (`q`), a track is `track:<id>`; the served neighbours route reads each (`$lib/library/viewerContext`). The grid-return anchor now also works on a person's photos (`GridReturn`, shared with `LibraryPhotoList`) and on the search results (`SearchReturn`, which reads on to the page the photo is on).
- The About dialog opened from the logo sat in the 48 px top bar instead of the middle of the window: it was rendered inside the header, whose backdrop blur makes the header the containing block of a `position: fixed` descendant. `TopNav` renders it beside the header, like the navigation drawer.
- Picking a project of the other kind in the project picker (opened by the space switch) or the project dropdown opens that kind's home (`/dashboard` for a workspace, `/library` for a library), not the current section, which the server refuses on the other kind ("This project is not a photo library"). The same section is kept only when the kind does not change. One function, `switchTargetHref` in `$lib/projects/spaceSwitch`, decides.

### Changed

- A labelled space switch, "Library | Workspace", sits in the top bar before the project switcher (and at the top of the mobile drawer). It is the `Segmented` radio group (WAI-ARIA APG radio group: the checked radio is the tab stop, arrows, Home and End move and check) and its checked option is the active project's served `kind`. Choosing the other space opens the project of that kind this tab used last (`sessionStorage`, a UI-only per-tab preference that is checked against the served list before use), else the only project of that kind, else the project switcher opened on that kind (with "Show all projects"), else `/projects?create=<kind>`, which opens the create dialog on that kind. "Only one" and "none" are claimed only from a page the server says is the whole list (no `next_cursor`); on a longer list the answer is the picker. To make room the bar is icons only for the switch below 1280 px (each radio named by its tooltip), the kind chip on the project button is left out between 768 and 1023 px, the app name shows from 1280 px, and the nav and bar padding tighten below 1280 px; a stubbed test measures that nothing overlaps or is cut at 768, 900, 1024 and 1280 px.
- The project switcher lists two labelled groups in its one listbox, "Photo libraries" and "Workspaces" (`role="group"` named by its heading, APG grouped listbox), and its button names the active project's kind in a chip ("Library" or "Workspace") beside the name. The keyboard highlight and Enter walk the shown rows across both groups; "Recent" is hidden while the list is narrowed to one kind.
- "Send to project" ends with an "Open <workspace>" link inside the success message (a real anchor into that workspace that also closes the dialog), in place of the button beside Close.

- A library's header shows only the sections whose pages use routes a library may call: Library, Ingest, Models and Settings. Dashboard, Classes, Workspace, Data quality, Export, Train and Bake-off are gone from its nav and drawer, and a link to one (a bookmark, or the project switcher carrying the section over from a workspace) opens the library home instead of a page of `409 project_is_library`; `/p/<slug>` opens a library on its photos. One table decides it (`SECTION_TABLE` in `$lib/projectPaths`, a `kinds` entry per section), and the settings sidebar leaves out Curation scores for a library.

- A library's Ingest and Settings leave out the pieces whose routes the server refuses it: no Import dataset tab (the probe of `/datasets/formats` is not made either), no clustering hand-off or cluster run in the Pipeline rail, no Test panel on a prompt pack, region profile or open vocabulary, and no Curation scores in the settings sidebar. A library that opens `/settings/scores`, `/ingest/imports/<id>` or `?tab=import` lands on the settings home or the Ingest tabs. One table decides it (`$lib/projects/projectPanels`).

### Fixed

- nginx now sends the bytes of a library video itself (`X-Accel-Redirect`): the video location sends `X-Accel-Support: x-accel-redirect` to the API (every other API location clears a client's own value), and two `internal` locations, `/_op_store/` and `/_op_source/`, serve the store and the source folder from read-only mounts at `/data/store` and `/data/source` with `sendfile`, `tcp_nopush`, `max_ranges 1` and the security headers. A file nginx cannot open falls back to the API stream (`@op_video_stream`). The image copies `nginx-accel-file.conf` into `/etc/nginx/snippets/`; the root `docker-compose.yml` mounts the two folders into the `cropwright` service.
- Video bytes through Cropwright's nginx cost the proxy more work than they need: with `proxy_buffering off` nginx reads the upstream in one memory page (4k or 8k) at a time, so a 4 MB range took about 500 read and write rounds, and the proxy used 3 cores for 20 players. The video location now reads 64k at a time (`proxy_buffer_size 64k`).
- Focus did not return to "Name this person" after its dialog closed: the name field takes focus as the dialog mounts, before the dialog's focus trap ran, so the trap took the field for the opener and restored focus to an element that was gone. `Modal` reads the opener while it is created and hands it to `trapFocus` (`returnTo`), so every dialog with an autofocused field returns focus to what opened it.
- Settings, Region profiles scrolled the whole page sideways at 800 and 430 px: the hidden "Actions" column label of the profiles table is absolutely positioned and its scrolling box was not, so it sat at the far end of the table outside the clip. The profile, prompt-pack and open-vocabulary tables are positioned like the other scrolling tables, and a scan test (`scrollRegions.scan.test.ts`) fails on a focusable scroller that is not.
- The field help beside a preset's body scrolls inside a box the keyboard could not reach (axe `scrollable-region-focusable`); it is a named, focusable group now.
- Text colour contrast on the preset and region-profile editors: a field the saved revision does not use was dimmed with `opacity-60` and its note had a `/80` alpha, which fell under 4.5 to 1. The field now carries a warn-coloured edge and the note the plain token; the same alpha and opacity text hacks are gone from the issue lists, the crop cards and the promote and auto-label panels, and `designRules.scan.test.ts` fails on a text colour with an alpha.
- Two controls did nothing when pressed in a state where there was nothing to do. Format on a preset's body is switched off (with "Already formatted" as its tooltip) when the text is already in its indented form, and the editor's Fit the picture and Zoom out are switched off (with "The picture already fits") while the picture is shown whole. They use `aria-disabled`, so the keyboard keeps its place; the keys still work.
- A body over the proxy's cap is refused with the API's own 413 body instead of nginx's HTML page. The ingest, general API and dataset upload locations send nginx's 413 to a JSON location (`error_page 413`, `default_type application/json`) that answers `{"detail": "File too large. Maximum: <N>MB", "max_file_size_mb": <N>, "code": "proxy_body_too_large", "request_id": ...}` with the cap of the location that refused (`OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` or `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB`). The ingest run still stops on the proxy's refusal (it now keys off `code`, where it keyed off the body being text) and still halves a chunk once on the backend's own 413.
- The Send to project dialog says how many photos of the selection the server left out because they are in the trash ("3 photos left out because they are in the trash."), next to the line for photos left out by rules. The count is the served `n_left_out_trashed`, summed over the parts of the selection; a selection that is all trashed now says why "None of these photos can be sent."
- The Settings, Models page scrolled sideways at 430 px: the hidden "Actions" column label of the endpoints and local-model tables is absolutely positioned and its scrolling box was not, so it sat at the table's right edge outside the page. Both boxes are now positioned. The "What the count colours mean" button on the Classes rail had no tooltip (an icon-only button needs both its name and a tooltip).
- Two serious axe findings of the live sweep: a link inside a sentence (the ack hint on Settings, the ingest-profile link on Ingest policy) was told from the words only by colour, so every `p a` that is not a button or chip is underlined in the base layer (WCAG 2.2, 1.4.1); and a table scrolling inside a named box (Encoders, Embedding spaces, Documents, Profiles, Sets, Packs) had no keyboard stop at phone width, so each takes `tabindex="0"`, pinned by a scan test.
- A box drawn on a photo that selects another object is marked `data-target-size="drawn"`: it is as large as the object it marks (WCAG 2.2, 2.5.8 "essential"), and the object list beside the picture is the 24 px route to the same act. The audit tooling reads the mark, and no longer reports text cut with an ellipsis and a tooltip that holds the whole text (UX rule 6.2) or the image editor's drawing surface as clipped text.
- Controls under the 24 px pointer target (WCAG 2.2, 2.5.8) that the live audit measured: the count buttons of the Train cohorts table (a one-digit number was 9 px wide; the new `.link-cell` class gives a table-cell button its 24 px), the rows of the image editor's object list, the class name button of the Classes table, the "classes with no validated crops" toggle of Export, the name label of a profile checkbox (This endpoint is outside this deployment) and the Curation scores checkbox (its cell is now the label).
- The large face on "Same person?" showed a broken picture: it asked the face thumbnail route for 640 px and the route serves 32 to 512 (422 otherwise). `faceSrc` now keeps the edge inside that range, and a contract test pins the range to the generated spec.
- Every JSON request from the library screens was sent with a doubled content type (`application/json, application/json`) and refused with a 422; videos that need preparing never played. `apiFetch` now builds a case-insensitive `Headers` object and sets the JSON `Content-Type` and `Accept` only when the caller did not, so no module names the JSON content type any more. The stubbed e2e stub answers 415 and fails the test when a request carries more than one content-type value.
- The combine wizard no longer offers a library as a source (the server refuses it with `source_is_library`; a library's photos leave by send to project).
- A library project no longer asks the workspace `GET /map` when the project opens: the backend answers a library `409 project_is_library` on every workspace route that reads photos, and a library's own map is `{L}/map`.

### Added

- Exclusion routes: the endpoint catalogue test now resolves `POST /library/exclusions/*/sweep`, `GET /library/exclusions/*/candidates` and `POST /library/exclusions/*/candidates/decide` against the contract (the backend serves the search for more photos of a person, its candidates and the decision on them); the screens already call them.
- Library memories: the endpoint catalogue test now resolves `GET` and `PUT /library/memories/*/timeline` against the contract (the backend serves the slideshow timeline of a memory). No screen uses them yet.
- The nginx access log no longer records the Google sign-in code: a request whose query holds a `code` is logged as its path only (`/?code=...&state=...` becomes `/`), and the query of a Referer is never logged. `src/lib/nginxAccessLog.test.ts` runs the two `map` blocks of `nginx.conf` on sample addresses.
- Library events routes: the endpoint catalogue test now resolves `GET /library/events`, `GET /library/events/*` and `POST /library/events/rebuild` against the contract (the backend serves them).
- Library filter: the terms `event` and `trip` (lists of event ids) are part of the empty filter the Photos timeline sends, so a list can be narrowed to one event or trip. No screen sets them yet.
- Text on objects (a workspace project; on stub data until the backend lands): a Data page with three tabs. Groups lists the items whose boxes carry one text, largest first, with a picture, the text, the photo count and the dates; a group opens its photos, each opening the item in the Workspace. Search finds photos by reading, with exact, close or part-of-the-text matching, asked of the server; the text is never put in the address. Privacy shows the modes the server offers, the deployment ceiling and what is in effect, and saves the chosen mode and how many days stored text is kept against the revision on screen, with the server's sentence when it is refused. While the effective mode is off, every tab says that no text is stored and shows no reading.
- Text on objects: every word the screens show for a mode, a match kind, a tier and the two empty-screen sentences (Text on objects is not stored; No photo has this text) is the server's (`GET identity_text/words`, one read per session through `api_identityText.ts`); the table that held them in the page is gone. A screen that cannot read the words says why, with a retry, and an id the answer lacks shows as its humanised id. The Groups tab says "in text order" (the server serves the groups in the order of the folded texts, not largest first), and the page calls the groups route that now exists.
- Text on objects (a workspace project; on stub data until the backend lands): a Data page with three tabs. Groups lists the items whose boxes carry one text, in the order of the texts, with a picture, the text, the photo count and the dates; a group opens its photos, each opening the item in the Workspace. Search finds photos by reading, with exact, close or part-of-the-text matching, asked of the server; the text is never put in the address. Privacy shows the modes the server offers, the deployment ceiling and what is in effect, and saves the chosen mode and how many days stored text is kept against the revision on screen, with the server's sentence when it is refused. While the effective mode is off, every tab says that no text is stored and shows no reading.
- Text on an object, in a box's panel: a reading that a vote over the frames of one object decided shows its confidence tier and how many frames agree, with the vote id behind an info button. Nothing shows for a box nobody voted over, or while text is off.
- Library, Exclusions (on stub data until the backend lands): a list of rules (a person, an object, text, dates, a date or holiday of every year, a country or an album) with the served counts of what each leaves out, what waits for review and what is not processed yet, and a switch to turn each on or off with Undo. A new rule opens with the served preview by surface; the holiday picker lists the holidays of the library's country. A rule's page changes its level, on or off and note against its revision, shows the coverage (never finished while photos wait) with the audit of earlier runs, searches again for a person, and removes the rule with Undo. "Review photos" decides the candidates one at a time with the review keys. "Remove all rules" shows the served count first. A switch for finding a person's body when the face is hidden writes the library setting. Mount points: "Exclude…" in a person's menu and an object chip's menu (a link that opens the form with the subject filled in), a notice above an excluded photo in the viewer and a section in its info panel. Routes: `/library/exclusions`, `/library/exclusions/{id}`, `/library/exclusions/{id}/review`. The object chip is now a menu: Remove filter sits in it.
- Library, Exclusions: the names and sentences of levels, kinds of rule, kinds of evidence and results of a search come from the server (`options` of the rules list), not from the page; a screen away from the list (the notice above an excluded photo, a rule's page, the candidates review) reads them once, and a code stands in for its words until they arrive.
- Library, Things: the title of a thing's photo page is the label the server gives for that thing (`GET {L}/meanings/{meaning_id}`), no longer carried in the address (`?label=` is gone); the things routes are served by the backend, so the endpoint catalogue no longer lists them as pending.
- Library, Things: a Things screen lists what the photos show (pets, places, scenes) under the group headings the server gives, with each thing's photo count ("10,000+" at the cap); a card opens that thing's photos, paged by the served cursor; when things are off the page shows the server's sentence that says why.
- Library, photo info: a "Things in this photo" section lists what the photo was recognised as, each with a link to that thing's photos and a "Not this" button that takes the match away at once and for good and offers Undo.
- Library: the calls for things (the page of things with counts, whether they are on, one thing's photos, what a photo was recognised as, and "Not this") are in `api_libraryThings.ts`; the five routes are listed as pending in the endpoint catalogue until the backend lands them (no screen uses them yet).
- Library: the sidebar has a Curate group for the curate screens (no entry in it yet); the tests of the mount points keep the real fillers and put them back after each test, so a filler added to a slot no longer vanishes for the tests that run after it.
- Region profiles: the text recogniser is a served choice (`text_recognizer`: the text detector and recogniser, or the opt-in line reader) with the line reader's model and version beside it; the lists come from `GET /config/vocabulary` (`text_recognizers`, `ocr.line_reader_models`), nothing is listed in the page.
- Library: the generated wire types carry the models of exclusions, stacks and assisted culling (no screen uses them yet).
- Library stack and culling routes: the endpoint catalogue test no longer lists `GET /library/stacks`, `GET /library/stacks/*`, `POST /library/stacks/*/top`, `POST /library/stacks/*/keep_top`, `DELETE /library/stacks/*` and the four `/library/culling/*` routes as pending, because the backend serves them and the contract holds them.
- Library: the generated photo types carry `stack_size`, the `stack` badge and `excluded_by` (no screen shows them yet).
- Library: the generated library filter type has `collapse_stacks` and `quality` (not sent by any screen yet).
- Library settings (on stub data until the backend lands): the language of titles and who writes memory titles, whether memories are made, the home place (the suggested one with a press, or found by typing) and the holiday country and region, whether calendar descriptions are kept, hiding low-quality photos and suggesting excluded people seen from behind. A switch or a pick applies at once with a message and Undo; every write carries the revision on screen, and a stale page is refused in the server's own words. A line says whether things in photos are on or off and why. It is in the Create group of the library sidebar.
- Library, Events and trips (on stub data until the backend lands): the events and trips found in your photos as cards (cover, title, when, where, how many photos and the calendar entry that names the event), with a switch for All, Events or Trips kept in the address, more cards by cursor, Update events and Rebuild all events (the job is followed and the list read again). An event opens with its chapters, the things its photos show and its calendar entry. Both are in the Create group of the library sidebar.
- Library, Calendars (on stub data until the backend lands): connect Google Calendar either by returning to this page on its own or, from another computer, by pasting the address Google ends on; add an ICS file or link; see each connected calendar with its state, last read time and how many of its calendars are on, read it now, switch its calendars on and off (with Undo), reconnect one that stopped working (a banner says which) and disconnect with a choice to keep or delete what was stored, with the deleted counts shown. Calendar matches are reviewed one by one with the server's reasons, and accepted or rejected matches stay listed. The Calendars entry opens a new Create group in the library sidebar.
- Library, Calendars (on stub data until the backend lands): coming back from Google sign-in on the root page now finishes the connection in the library named by the sign-in's state and opens its Calendars page. The server's sentence is shown if it refuses, and nothing about the sign-in is kept in the browser.
- Library, Calendars: cancelling at Google's sign-in (`/?error=access_denied&state=...`) now finishes in the library the state names, shows the server's "cancelled" sentence and opens its Calendars page. A return that no library can finish (an unknown or non-library state) goes to the dashboard without `state`, `code` or `error` in the address, instead of carrying them along.
- Library sidebar: a Create group for the screens of events, calendars and memories (no entry yet).
- Library, Stacks and culling (on stub data until the backend lands): a Curate sidebar entry Stacks with two tabs. Stacks lists the near copies of the duplicate run by their top photo and size, with "Find near copies again"; opening one shows every photo best first with the server's reasons and score, lets you make another photo the top (kept through every later run, written against the revision on screen), keep the top and trash the rest, or break the stack apart (each with the served count and Undo), and opens the duplicates dialog to change what is in it. Culling shows the suggested picks and rejects with the measured value and limit behind each, counts the photos an apply would mark before it writes (one undoable operation), and opens the limits and weights in a drawer built from the served profile. A photo tile in a stack shows the stack size. The Photos list gets two switches in its filter bar, Stacks (collapsed or open) and Quality (default, low quality or not low quality), kept in the address; a term left out is the server's choice. The hide low quality setting is a switch on the Culling tab.
- Library, photo viewer: the info panel's File section lists every file of the photo's bundle (the photo's own file, then a RAW, an edited render, a Live Photo clip, a recipe or a sidecar) with its name, served kind and size and a Download link for each (`FileFacts`).
- Library, video page (tests only): a library of videos with GPS tracks and no located photo shows its route and marker, because the served map answer is now available for it; the stubbed page test covers that case.
- Library, Trash: the trash has a tab each for photos, videos and GPS tracks, with the served counts; a video or a track is selected and restored like a photo, and Empty trash names all three counts. A video page and a GPS track page have a Move to trash action with a confirm step and an Undo in the toast.
- Gate tooling (tests only): the audit scripts take `--live` against a running deployment, the live route sweep visits every route with real ids and runs axe at 1440 and 430 px, `--screenshots-dir` collects the video-on-map pictures, and the live tier turns every skip into a red under `OP_E2E_GATE=1`, checks the stack is steady first and keeps a trace of each failing test.
- Library, Metadata: Export sidecars is served by the backend now (`POST {L}/sidecars/export` answers the job to follow; sidecars go under the library's derived folder, never beside an original, and the destination `beside_original` answers `409 sidecars_beside_disabled`); the route is no longer pending in the endpoint catalog.
- Library, People: the endpoint catalogue no longer lists renaming, hiding, merging, splitting, confirming, rejecting and forgetting people as routes still to come; the server serves them now.
- Library, People: the endpoint catalogue no longer lists the people list, a person's page, its faces and its suggestions as routes still to come; the server serves them now.
- Library, a video on the map (on stub data until the backend lands): a video page that plays the video beside its route, with a dot on the route that moves as the video plays. Drag the dot and the video jumps to that moment (it pauses while you drag and goes on after); scrub the video and the dot follows. The dot is a real slider for the keyboard and screen readers (arrows step one recorded point, Shift ten, Home and End the ends; its spoken value reads the time, the length and the speed). "Follow the video" keeps the dot in the middle of the map and switches itself off when you pan or zoom. A video the browser cannot play shows the server's sentence while a version is prepared (progress while a transcode is part ready; Retry only when the server allows it); a route that is missing, not stored, outside the video or without a time says the server's reason beside a player that still plays. The track page gains "Play the video" on a video's own track and "Videos along this track" on a GPX track.
- Library (a project the server marks `kind: library`): a Library group first in the header and a sidebar with every gallery screen (a screen still to come says so). Photos is the timeline: months laid out from the served counts, a month's photos read only as it nears the screen, at most 600 tiles in the page, no jump when a month above loads; ThumbHash placeholders under the served thumbnails, served badges, a year scrubber with a date bubble, arrow-key moves. Selection by check, Ctrl or Cmd, Shift ranges (months not loaded go to the server as month keys), a month's Select and select all; a bulk bar with Favourite, Move to Trash and More, each act answered with the served count and Undo; `library.*` keyboard actions. `?class=` narrows the timeline, shown as class chips. Mount points `tile.badge`, `list.filterbar` and `class.chip.menu` for later screens. Coded on stub data: the library routes are listed as pending in the endpoint catalog until the backend serves them.
- Library, Metadata: what the files say about their cameras. Counts of files with no capture time, files that could not be read, files with a location and tracks; one row per camera (photos, videos, dates, where the times came from, time zone offsets) with sortable columns; Export sidecars queues the export and says when it is done. Loading, empty and failed states; on stub data until the backend lands.
- Library, People (on stub data until the backend lands): the People grid (round faces, names or "Unnamed person", served photo counts; filters for named, unnamed and hidden people and three orders, all asked of the server; "Show more people" pages by cursor; the grouping status with "Group new faces"); choosing people to merge (a dialog asks which one to keep) or to hide (with Undo). A person's page shows their name, photos (the library timeline narrowed by the `person` filter) and faces, where faces can be marked "not this person", confirmed, split off as a new person or used as the cover; naming and hiding are written against the revision on screen. "Same person?" reviews the suggestions one at a time (Enter yes, D no, N skip, arrows to move; the review keys) or all at once, each verdict with the served count and Undo. "Forget this person" shows the served counts of a dry run and the backend's own sentence about models, and asks once. The `person.menu` mount point is offered on the person's menu (empty). Routes: `/library/people`, `/library/people/{id}`, `/library/people/{id}/review`.
- Library collection and utility screens, on stub data: Albums (cards, New album, an album with Edit, Delete and Remove from album; Favourites is the served favourites album), Smart albums with the rule builder (nested all, any or none groups on the served schema, live preview, Save held back until complete), Keywords (tree with counts, New, Rename, Delete), Recently added (the served `added` order), Duplicates (exact groups in the near-duplicate dialog), Hidden, Archived and Trash (days left, Restore with Undo, Empty trash after the served counts). Photos and these lists share `LibraryPhotoList`; the timeline store takes an optional served `order`.
- Library photos made of several files (on stub data until the backend lands): the tile says Live, Edited or RAW; the viewer plays a Live Photo's motion on hover or press (muted, with a line when the clip cannot play), shows the edited version and switches to the original, and the info panel lists the member files.
- Library, Places, tracks and Search (coded on stub data like Photos): Places shows cover cards that open a country, then its regions and towns (the steps are in the address), a map of every located photo whose cell opens the photos inside it, and the GPS tracks; a track has its line on the map, a time slider that moves a marker along the served points and a pin for each photo taken along it. Search suggests as you type (a place, keyword, album, object, camera or text in photos), a picked suggestion becomes a filter chip, and facets (year, objects, country, camera, lens, keyword) narrow the results by a press; the words, chips and facets are in the address; results use the timeline tile and bulk bar.
- Library, Send to project: every part of a selection is posted at once and the jobs are followed together as one progress (running while any part runs). The server runs the parts side by side, and a part sent to a project the first part is still making waits for it.

- Library photo viewer (`library/photo/<id>`): the photo full screen with a filmstrip of the photos around it from the served context, zoom, faces drawn on request and named by person, and the keys: arrows and `[` `]` step, Esc closes and returns focus to the tile, F, P, X, U and Delete act on the photo with Undo. An info panel gives every value with where it came from (the file, a GPX track, you), and the mount points `viewer.banner`, `info.panel`, `files` and `actions`. Metadata edits as dialogs with the server's dry run before anything is written, then Undo: capture time (move, set, time zone), location, keywords, title and caption, and geotag from a GPX track with upload. "Send to project" in the bulk bar's More menu copies a selection into a labelling project (or a new one) with the served counts and a followed job. An Escape that closed a dialog no longer closes the dialog under it. Coded on stub data: the new library routes are pending in the endpoint catalog.
- Library video player parts (on stub data until the backend lands): a shared video player built on Video.js 10 (play, seek, volume, speed, quality, captions when the file has them, picture-in-picture, fullscreen and the keyboard keys of its skin, named for screen readers; a skeleton until the video loads; HLS through hls.js), the rules that put a marker on the GPS route for a moment of a video and turn a dragged marker into a moment, and the playback controller that tells the server what the browser can play and follows the server's plan, preparing a playable version when the browser cannot play the file. Video bytes now stream through their own nginx location without buffering. The route map set-up moved into `mapSetup.ts`; the track page is unchanged.

- Library, a video on the map: the words for where the route comes from ("GPS from the video", or "GPS from" the GPX file's name), for a library with no map and for a video with no route to show now come from the server with the route, and the page no longer reads the GPX track to find the file's name. The video page works against the real video routes (detail, track, videos along a track); the playback routes are still on stub data.

- Library selection: single photos and whole months chosen together go to the server as one request, so a mixed selection is one write, one operation and one Undo (more than 5,000 single photos still go in requests of 5,000). The timeline scrubber no longer prints a year mark for the "No date" bucket; the bucket keeps its place on the bar and in the keyboard walk.
- Library, Places: the map and the places list now read the library's own routes (`GET {L}/map`, `GET {L}/map/cells`, `GET {L}/places`), so a photo whose location you edited or took from a GPX track is on the map where it now is, and the places show countries, regions and towns from the photos' positions. The map and the places no longer depend on stub data.
- Region test: the typed copy of a candidate box lists the four vote fields (`text_tier`, `text_frames`, `text_frames_agree`, `text_vote_id`) the server now serves; nothing is shown from them yet.
- Library, memories (client only, on stub data until the backend lands): the calls for memories, the featured photos, a memory's slideshow timeline, the music library and renders, with the words for a memory's state, a track's mood and a render preset pinned to the generated contract enums.
- Library, memories: the slideshow model that says what is on screen at a moment from the served timeline (title card, shots at their served times, dissolves, end card), and when a photo is shown whole on a blurred fill because a motion rectangle has another shape than the output.
- Library, Memories (on stub data until the backend lands): the Memories screen under Create shows today's photos from earlier years and the memories of one state (Suggested, Saved or Dismissed, kept in the address) as cards with their cover, title, dates and served photo count, a New mark until the list has shown a memory once, and Show more memories by the served cursor. Empty, loading and failed states; each says what is missing and the next step.
- Library, a memory (on stub data until the backend lands): the slideshow plays the server's own times (title card, each photo panned and zoomed through its served rectangles, dissolves, captions, end card) with Play, Pause and a position slider; a photo whose rectangles are not the shape of the video is shown whole on a blurred fill, as the render does it. The page lists the memory's chapters and why it was made; Save memory, Dismiss and Restore change its state with an Undo. Edit slideshow changes the title, the order of the photos (each keeps its time slot) and the music (the track the server suggests first), saved against the revision on screen with the server's own sentence when it is stale. Make video offers the three shapes, follows the render by its served status and plays the finished file; a render the server calls stale is shown as unavailable.
- Library, Music (on stub data until the backend lands): the music library as a sortable table of tracks with artist, mood, length, licence and whether the beats were found; Add a track takes the audio file, title, artist, licence and its link, an optional credit line and a mood (Calm, Warm, Upbeat or none); Delete asks once and says what follows. Empty, loading and failed states.
- Library, a memory: the pictures of a chapter carry a tooltip, the preview's position slider is a 24 px target, the player stays in view while the editor scrolls, and the editor's section headings no longer repeat their field labels.
- Library, Memories and a memory: closing the photo viewer returns focus to the featured photo or chapter picture that opened it, and the shape choices of the render dialog are disabled, with a tooltip, while the video is made.

### Removed

- The health types no longer carry `opensearch` (`GET /curation/health` and `GET /curation/global-status` drop the field with the search service).
- Delete project dialog: the "index <name> · N docs" lines are gone, and the project delete dry run, the project stats and the health answers carry no `indexes` (no project owns a search index).
- Combine wizard, step Options: the "Duplicate images" choice is gone (the server always merges byte-identical photos into the first source's copy); the request no longer carries `dedup`.
- Projects page and create dialog: the shard capacity footer, the "Capacity is unavailable" note and the create-dialog capacity notice are gone, and Create is never disabled by capacity: no per-project index exists, so there is no shard budget (the list no longer carries `capacity`; the create refusal `shard_budget_exceeded` and the warning `shard_budget_high` are gone).

### Changed

- Library, Exclusions: a rule's counts that the server could not finish in time (served null) read "Too many to count quickly" on the rule row and the preview, and a dash on the coverage panel, never 0; the "not processed yet" line is left out while that count is unknown.
- Library, Exclusions: a rule's coverage panel shows the served reason its photos wait (`waiting_note`, for example while face detection is off), and a text rule the server refuses (`text_rule_invalid`) shows the served message.
- Library metadata fixtures (`CaptureWire`, `CaptureLocationWire`): the stubs and the type fixture carry the reader's new served fields (serial suffix, software, title, caption, keywords read; speed, direction reference, datum). No screen shows them yet.
- Projects: the project summary and the create request carry the served `kind` (`workspace` or `library`) in the wire types; the create dialog's local `CreateProjectBody` and the "not in the wire type yet" note are gone.
- Export page, UX audit of the chapter 2 screens: "Freeze test set" is no longer a second primary button beside Export; a disabled Export says why in its tooltip; the freeze dialog says in plain words what it sets aside (no hash or seed talk) and what the percent is of; one frozen class reads "1 class". Every disclosure heading, export option label, detector switch and crop-card hover button is at least 24 px high, and a crop's select button has a tooltip. A crop card in a list no longer shows a details button, or VLM accept and reject buttons, when the list has nothing for them to do. Cluster list: it draws a skeleton while it loads, shows the shared error block with Retry when a read fails, and its filtered-empty text no longer says "serving partition".
- Library, UX round 3b: below md the tabs, the About button, the project switcher and the review's "Open the photo" are 44 px high; a fixed selection bar pads the scroll area under it by its measured height (search, people, a person's faces, the Photos timeline) and the faces bar stays one row with icon-only acts; a capped photo-list total reads "10,000+ photos" in every list header and the trash; a loading Trash, Duplicates, person and review draw the title, count line, action row and grid the loaded screen has; an empty person tab keeps one primary act; the failed photo box clears the previous and next buttons at 430; the unnamed-face row and box say they are not grouped into a person yet and Tab reaches the box; the camera table keeps names on one line; a failed Forget shows the served sentence inside its dialog; the GPX and new-keyword dialogs say why their button is off; the smart album form explains Kind and Pin.
- Duplicates: leaving the page while its groups load no longer throws "reading 'signal'" when the read fails.
- The cluster card's needs-review count means the objects in the cluster that no person confirmed yet (not validated); the comment on `needs_review_count` in `types.ts` says so. No behaviour changed.
- Export and Train name an export, never a server path: the export answers, the dataset list and the export status carry `export_name` (and `profile_name` for a single-class export) instead of `export_dir`, `path`, `manifest_path`, `data_yaml_path` and `current_symlink`; the Train form sends `dataset_export: {profile_name, export_name}` (the body `TrainStartRequest`; no path or lineage field) and the dataset picker keys a version by both names, so two profiles with the same version name stay apart; a run's lineage shows `export` (the name). Old runs' lineage keeps no path to read.
- Sort coverage (`GET /methods`, `GET /review/{tab}`): `field_coverage` is `0` when no item of the project carries the sort's field and `null` otherwise, read from the record on every request; `field_coverage_total` is the exact item total. Screens behave as before (only a confirmed `0` hides a sort); the type comments say so.
- Readiness types: `ReadinessCheck` carries the wire field `count_capped` (the contract test and the fixtures follow the generated contract); the check message the server writes says "at least N" for a capped count.
- Ready-to-train checklist and Train preflight: the unlabeled-objects check carries `count_capped` and reads "At least N" when the count stopped at its cap; the class-balance check counts what an export writes (a dismissed or excluded item is not counted); the "Latest export" row is judged from the export's record, and the Train preflight no longer lists an `export_generation` row (the export is current when no item changed after it was written).
- Import undo: the dialog no longer offers "Remove images this import added" and the report has no "Images deleted" row. An undo withdraws the import's claims and keeps every photo in the library (`remove_images` and `images_deleted` left the wire); it still lists "Images kept".
- Import undo: reverses the line above. The dialog offers "Erase the photos only this import added" again (on by default; `remove_images` is back on the request) and the report shows "Images deleted" beside "Images kept": the backend erases, for good, the photos the import brought in that no other import, combine or person's label holds.
- Cluster list: a run whose counts are still being written answers `filling` with a served message and no cards (the grid shows the message instead of a wrong count); the list no longer carries the image-join note.
- Cluster cards: the review count (`needs_review_count`) is always a number on a served card (for now the live members not validated yet); the "— to review" unknown state is gone. A tab the server has not counted is still left out of the per-tab counts, never shown as 0.
- Region gallery: the item and box counts read as served, "10,000+" when the server stopped counting at its cap and "many" when it could not count in time. The note "some boxes not listed" is gone (the backend returns every matching box of a page item and no longer sends `rows_truncated`).
- Dashboard statistics: the counts come from the record's summaries (exact with no filter). The embedding card is hidden while the vector counts are not on the record (`embedding` is `null`, never a zero), the region counts are of region boxes, and `GET /stats/classes` serves only the typed per-class rows and thresholds (the raw `by_class` aggregation and `join_truncated` are gone).
- Assist: the proposal card's "N could not be written" is gone and the loop rollback sentence has no "(N conflicts)" (`AssistApplyResponse.conflicts` and `failed`, and `LoopRollbackResponse.conflicts`, left the wire: applying a proposal is a recorded label operation of claims, which has no lost write; `AssistApplyRequest.label_source` is only `human`).
- Label operations and undo: a label, move, discard, resolve or undo is written as claims, so there is no "conflict" any more. The undo dialog (`/label-ops`) lists restored, already undone and the three kept outcomes only (no "Conflicts" row, no "Conflicting items" list, no "Conflicts when written" fact), the selection and cluster toasts no longer say "blocked" or "blocked by worker" (a move whose job stopped early says so), the undo toast drops its "conflict(s)" part, and the discard and new-class resolve toasts drop the per-item conflict and failed counts.
- Gallery and image Table: the total reads "10,000+" when the server stopped counting at its cap and "many" when it could not count in time. The note "The item filter matched more images than can be listed; narrow it" is gone (a photo matches when any of its items does, with no cap), and the image Table sorts by unlabeled in both directions at any time (it was refused until every image was counted).
- Map: the note "The filter matches more photos than the map can use at once" is gone: the item part of a filter is answered in the same read, with no cap on the photos it matches.
- Review: the counter of a queue reads "10,000+" when the server stopped counting at its cap and "many" when it could not count in time. The queue rail serves each queue's count the same way, and a queue that cannot be read yet comes with its reason and is shown disabled instead of as empty; "Find disagreements" in the next steps says so in the same way.
- The live event stream reads the photo of a `crop.created` event by its `image_id` (the event no longer carries `image_path`).
- Object lists (Matching items, Detections, Table): a total the server stopped counting at its cap reads "10,000+", one it could not count in time reads "many", and the note of items left out marks a capped count with a plus.
- The item panel no longer shows the photo's server path (the "src:" line); the item and region rows carry no path field, and a photo is found by its id and the served image URLs.
- The breadcrumb of an ingest profile editor links to Ingest policy (which lists the profiles), and the Settings sidebar marks Ingest policy there instead of General.
- Boxes by detector: each detector's boxes, chip, label tag and object row carry its own colour (`--color-detector-1..6`, in served order), and box labels no longer overlap in the overlay or the editor.
- Ingest: "Ingest N paths" is a secondary button beside the primary "Start bulk ingest"; a batch toast follows the served status (a partial result is a warning, not a success) and below 768 px sits under the top bar.
- Config editors show "No revisions yet" when a document has no revisions; the settings header names the project once; the photo overlay's close button sits inside the dialog at 430 px.
- Workspace rail: a queue the server cannot read yet shows disabled with its reason under the name, and no count; counts read "10,000+" or "many" like the review header.
- Projects page: the project list shows exact images, items and validated counts read from the record, and the "Embedded" column is gone (the list no longer carries `items_embedded`; a project's own statistics still do).

### Added

- Export page, Training set: one switch per detector (two versions of a model are two rows, each saved at once with its served counts), the count an export would write, a Detector control, the lists "In the training set" (Ignore all matching) and "Left out by you" (Restore all matching), and an Undo for the section's own last act. Ignoring and restoring items are label operations (shown in Label history as "Ignored" and "Restored") and Undo goes through `POST /label_ops/{op_id}/undo`, so every object gets back the reason it had; the old Undo of a restore sent the reason `ignore` again. `batch_exclude` and `batch_unexclude` serve `op_id`; the exclude dialog shows the served sentence of the chosen reason.
- Exclude reasons: the server serves a new reason, "Left out of the training set" (`left_out_of_training`), with a `confirm` sentence (`ExcludeReasonEntry.confirm`, `null` for the other reasons); the item filter types name its `detectors`, `in_training_set` and `excluded_reason` fields (the screens that use them come with the training-set screen).
- Boxes by detector: on a photo found by two or more detectors, the photo overlay and the image editor show one switch per detector (name, and version when one name has two), from the served `detectors` list; switching one off hides its boxes, and in the editor also drops them from the object list and Tab order. The choice holds for the session and resets with the project.
- Settings is a left sidebar (a select below 768 px) over one route per section: Project (General, Ingest policy, Open vocabulary, Embedding spaces, Cluster profiles, Assist-loop presets, Near-duplicate profiles), Labelling AI (Prompt packs, Region profiles, Models and VLM, Curation scores), Deployment (Serving profiles) and Personal (Keyboard shortcuts). A section whose feature the backend does not serve is absent. The sidebar search (`/` focuses it) filters a static index; each page shows its scope as a badge. Keyboard shortcuts is a searchable table with a sticky Save / Discard bar (`ui/SaveBar`).
- Train: the training cohorts are one sortable, filterable table (a row per class, a column per cohort, empty rows hidden) from `GET /training_cohorts/summary`; a count opens its preview in a Drawer. The preflight folds the passing checks into one disclosure. New `ui/DataTable`.
- Data quality (was Quality): URL-bound tabs, one empty state on an unaudited project, and each image duplicate group links to the Workspace filtered to it.
- Ingest: URL-bound tabs (Upload, Server folder, Sources, Import dataset, Activity), a detector chip in the header and a sticky Pipeline rail (images, pending detection, the cluster run and its Activate button). The detector card says what class a detection gets from the ingest policy instead of "Assigns a class: no".
- Dashboard: a next step that offers an action (`WorkflowStep.action`, adopt detector classes) shows a button; it opens the adopt dialog (the served dry run, then Confirm, then the items left over and a link to the Label history to undo). The primary button is the one the served next step names; a failed Detections read is an ErrorState with the request id and Retry.
- Design system: tokens in `app.css` `@theme` (surfaces 0-3 and the nav surface, lines, text, elevation e1-e3, accent and semantic colours, box tones, radii, a 11-28 px type scale, focus ring), and a UI kit in `$components/ui/` (PageShell, PageHeader, Card, Section, Tabs, SidebarNav, Segmented, Button, Chip, Badge, Kbd, EmptyState, ErrorState with the request id and Retry, Skeleton, Drawer, Popover, Menu, Icon).
- Icons are Lucide SVGs (`@lucide/svelte`); no emoji or Unicode glyph is used as an icon. A scan test fails on emoji, glyph icons, `text-[Npx]` and raw palette colour classes.
- The top bar is 48 px on the nav surface with a shadow and blur, grouped Dashboard | Data | Model | Quality | Settings, with a drawer below 768 px; the breadcrumb names the group and page instead of repeating the nav; a 404 inside a project keeps the bar.
- `ApiError.requestId`, read from the `X-Request-ID` response header.
- Embedding is a Workspace view: the embedding scatter follows the filter (the rest is dimmed), is coloured by the served class legend with its counts, a lasso selects items for the bulk bar, a click opens an item in the details panel, and a box drawn on it (Shift+drag or Draw a box) becomes an "Area: embedding box" chip that filters every view.
- One "AI" menu in the Workspace view bar: the Auto-label run with its settings (no VLM needed), and, while the project has an active VLM, Assist on the selection (or the scope) and the auto-label loop with its status on the button. Without a VLM the last two are disabled with a link to Models settings.
- Preset editor field help: beside the JSON body, a Fields list from the server's schema (type, required, default, choices, limits, description, at every depth). The activation targets are the ones the server serves for the kind, and a cluster profile refused on the other target's axis shows the server's `axis_target_mismatch` message.
- Embedding spaces follow a build started anywhere: the list names each space's newest run, so a running build shows its progress and Cancel build, and a finished one shows its last status. Each non-primary space has an Evaluation button, and Promote shows the same panel: the evaluation runs the server recorded, as stored.
- Presets: serving profiles (deployment-wide), cluster profiles, assist-loop presets and near-duplicate profiles each have a list and an editor under Settings (`/settings/presets/<kind>`). New, Clone and Delete; Save sends the revision it was made against and a stale one is the server's 409 with "Reload" and "Keep my edits"; a refused body lists each field the server names; Activate shows what is active now and what will be, per target for cluster profiles.
- Embedding spaces page (`/settings/embedding-spaces`): the project's spaces per target, the encoders the deployment can serve (with why one is unavailable), Register, Restart or backfill, Promote (the server's `embedding_space_not_ready` and `embedding_evaluation_missing` refusals, with Promote without an evaluation offered only after the second), Retire a non-primary space, and Cancel build. A build started on the page shows the served run's job status and document counts.
- Map is a Workspace view with area filters: served counts ("1,920 located · 88 without location"), cells and single-photo pins, a cell's served summary with its first 12 image cards, and Shift+drag or lasso area selection that becomes a filter chip for every view.
- Review's item details are the Workspace details panel: the Review pane and the panel no longer repeat the class, label source, scores, VLM answer and source image, and the pane's own Details disclosure is gone.
- Review has the semantic search box: a text query runs over the Workspace query (filter, queue and its filters) and its results replace the queue, with each match score.
- Review offers the server's sort options for the open queue (the shared Sort menu, `sort_review` in the address); a queue opens in its own order.
- Review is a Workspace view. `Enter` on a Detections card opens it at that item and `Esc` returns to the same card; the rail lists the served queues (To label, Check machine labels, Disagreements, New class proposals, Audit sample and the region queue) with their counts under the filter.
- Workspace page (`/workspace`) with Clusters and Detections views, a served queues and classes rail, a details panel, a bulk bar that states the served selection summary and dry-runs every action, and a class picker with inline create. The filter, queue, open cluster and selection stay when you switch view; Back restores the previous view.
- Ignore reasons are the served list (`GET /exclude_reasons`).
- Image editor (`/images/<image_id>`): draw, move, resize and delete boxes, class picker with inline create, undo and redo, autosave. It walks the Workspace list it was opened from (`Shift+O` opens it from the Workspace); its keys are the `editor` keymap context.

### Removed

- The "Embedding plot" toggle of the cluster list and the plot's own class and cluster scope: the Embedding view replaces them and takes the Workspace filter; its inline Assign and Move bar is the Workspace bulk bar.
- The Dashboard Auto-label panel and the Clusters auto-label loop panel: both live in the Workspace AI menu. The Dashboard action now links to the menu (or to Models settings when no VLM is active).
- `/map`: the Map is a Workspace view (`/workspace?view=map`) with area filters; its crop side panel is the cell details.
- `/review`: Review is a Workspace view (`/workspace?view=review&queue=<queue>`); the top-bar Review link, the Review tab bar, the strategy row, the diverse overlay, the semantic search box on Review, its own filter bar and its own class picker are gone (Review uses the Workspace filter and class picker).
- `/clusters` and `/clusters/[id]` (open a cluster with `/workspace?view=clusters&scope=cluster:<uid>`), the class sidebar and the cluster toolbar.
- Gallery view of whole images with served boxes and counts; crop dialog siblings open their crop.

### Changed

- Ingest policy form: the class resolution defaults to `by_name` and its help says it adds the registry class when it is missing (the detector's class is now a machine label by default).
- The editor toolbar is three segmented groups of 36 px icon buttons. Dim text is `fg-3` at 4.5:1 or better on every surface; text on tinted backgrounds uses the `-text` colour variants.
- Borders now take the colour their class names: the default hairline moved into a CSS layer so it no longer overrides every border-colour utility.
- Z undoes a single label write (Review, the Workspace cluster and detections views) through its served label operation, so the same undo is in the Label history after a reload; the client keeps no separate stack for label writes. The editor's class change undoes the same way; its own command stack keeps only geometry. Label history says how many bulk operations and single labels are kept.
- The image editor shows a minimap (a 160 px thumbnail with the boxes and the part in view) for a photo larger than four viewports; a click on it pans there.
- A near-duplicate representative's details open its group in the Workspace, where "Label whole duplicate group…" labels every member through the server's dry run (`{filter: {near_dup_group}}`).
- "Diverse sample…" is a Workspace selection action again: it starts the served diverse-selection job over the current filter, follows it, and makes the picked items the selection. `POST /select/diverse` takes the Workspace item filter as `scope.item_filter`.
- `GET /clusters` serves `hidden` (frozen-holdout and ignored items its filter leaves out); the Clusters view shows the same "N matching" note as the other views, with the served total and hidden counts.
- Ctrl/Cmd+A is one Workspace action (`workspace.select_all`) in every view that selects (Gallery, Detections, Table, an open cluster, search results): the first press selects the loaded page, a second on a full page offers "Select all N matching" with the served total. `cluster.select_all` and `clusters_search.select_all` are gone.
- Review's "Rank · clarity" row shows the served words ("2nd · sharp") instead of "#2 · b4.50".
- Review and the image editor share one filmstrip component (thumbnails around the open item with its served position); the two duplicates are gone.
- Gallery cards are one height: every thumbnail sits in the same 4:3 frame, the "+ more boxes" mark moved onto the thumbnail, and the grid rows are equal.
- A gallery thumbnail that fails to load is retried once after a second, then shows the server's source-missing badge (G-27).
- Items serve `clarity_label` (soft, clear, sharp) and `rank_label` (largest, 2nd, …), thresholds in `src/domain/item_labels.py`; the card chip shows them instead of "b0.14" (G-20).
- The source-image overlay labels every item box and draws region boxes only for the selected item; an "All regions" toggle draws them for all (G-19).
- Every grid pages by cursor: the shared pager follows the served `next_cursor`, a deep link loads the page that starts at the located item in one request, and no view sees a page number. The audit queue has Previous and Next.
- Image overlays draw the served boxes and names (`BoxLayer`); region boxes show their read text or the region name and number instead of "Object N".
- The source image of an item is reached through its `image_id`: `SourceImageOverlay` and the crop detail read `GET /images/{image_id}` (the image, its counts, every item on it and the boxes to draw) and draw over `GET /images/{image_id}/file`; near-duplicate image members take `GET /images/{image_id}/thumbnail` directly, so the page no longer looks up an item standing on each image. `GET /crops/{id}/context`, `GET /crops/{id}/image`, `GET /images/serve` and `GET /images/root/{alias}` are gone.
- Region box text: the wire no longer carries `text_engine_version`; the slot reads `text_reader` and `text_reader_version` (the model that read the text) and the config-test candidate adds `text_frame` and `text_conf_char_min`.

### Fixed

- Library list screens: the filter bar is hidden when nothing in it draws a control, so a list the stack and quality terms do not apply to (Hidden, Archived, an album) no longer shows an empty toolbar above its photos.
- Toasts: Dismiss and Undo are control-tier buttons (tooltip on Dismiss, at least 24 px targets, 44 px at 430 px wide).
- Library, Places: the trail links (All places and the steps) are control-tier links, at least 24 px high.
- UX audit: focus returned to a control drawn again after its screen closed (a track pin, a photo link) is judged on the control of the same kind and photo, not on the old element; stubbed tests press Escape in the viewer from a pin and a photo link and assert focus within 1 s.
- Near-duplicates: the selected level and purpose toggles are visibly selected, and a level never built offers "Build" instead of "Full rebuild".
- Matching items and the review queue say how many test-holdout and ignored items they leave out.
- Class sidebar and Classes table show each class's item count (`sample_count`) instead of a per-class cluster size the API does not serve (it read 0 for every class); the table column is "Items".
- Clusters page with no cluster: shows the server's reason and, when a built partition waits or none was served, the cluster run panel with its Activate button in place; the page reloads once a partition serves. The run message no longer says to review the partition first.
- Dashboard "Labeled by source" shows the served total and rows (imported labels included) and the served box coverage; the browser no longer sums or divides them.
- Similar-items, item-text and ignored views: the "Back to clusters" button wraps onto its own line on narrow screens instead of being clipped.
- Map page: without WebGL2 the map card says "Map needs WebGL2 ... N photos have GPS" instead of the page falling to "Something went wrong"; filters and the rest of the page keep working.
- Map page: points render again. The API client now parses every `+json` response (`/map/cells` answers `application/geo+json`); before, the body arrived as text and MapLibre tried to fetch it as a URL.
- Review sort chip: on narrow screens the sort label keeps a minimum width instead of collapsing, and the button's accessible name carries the sort, any applied fallback and the server's reason.
- Discard, new-class resolve and assist apply show items the server could not write (`failed`) apart from conflicts, instead of reporting them as someone else's edit.

### Added

- Near-duplicates page (`/near-duplicates`): per-level status and run history, a start control for a full or incremental run that follows the job and shows the server's refusal as sent (for example the 409 when the item level has no image-level run), the groups of each level and purpose (duplicates or leak groups) with thumbnails and the holdout mark, and a group dialog with pair decisions (`same`, `different`) and undo for the decisions made there. An advanced panel edits the `near_dup_profile` thresholds with the seeded defaults beside each field; a save writes the next revision, activates it and says both levels need a rebuild.
- Training form: when the served preflight is blocked, a "Start anyway (bypass blocking checks)" box (off by default) sends `force=true` with the start call; the server still refuses non-overridable checks and its message shows verbatim.
- Map page (`/map`): where the project's photos were taken, drawn with MapLibre GL JS from the server's grid cells (`GET /map/cells`, GeoJSON). The nav link shows only when `GET /map` says the project has stored positions and its location policy serves them; under `drop` the page says so. Filters are the shared item filter plus the capture days (`taken_from`, `taken_to`); a click on a cell of at most 200 photos lists them (the Matching items view) and a larger cell zooms in. Basemap tiles come from the served `tile_url` (`OP_MAP_TILE_URL`, OpenStreetMap by default), fetched by the browser. The shared filter also takes `taken_from` / `taken_to` / `image_id`.
- Creating a project follows the `project_create` job: `POST /projects` answers 202 with the project in `building`; the list shows `building` until the job ends, a failed build shows the served reason, and the project stays `failed` until it is deleted (#439).
- Backend v0.7.0 wire: clusters are addressed by `cluster_uid` (a string) everywhere; items carry a nested `cluster` reference and `embedding_states` per embedding space; label operations, crop moves, dataset uploads, cluster runs and partition activation answer 202 and are followed through `GET /jobs/{id}`; undo of a bulk label or move goes through the label operation (`POST /label_ops/{op_id}/undo`).
- Cluster run panel on the dashboard and the ingest hand-off: the serving partition, "Cluster items", and "Activate" for a ready pending partition.
- Auto-label runs the `embed_missing`, `vlm` and `finalize` stages with pause, resume and cancel, and shows the queued, paused and cancelling states.
- Assist loop: Pause, Resume, Cancel, Edit budget and Rollback are enabled from the served `control` block.
- Semantic search takes an embedding space and can fuse the other ready spaces; the result line names the space searched.
- A holdout freeze or training export refused with 409 `near_dup_stale` shows the stale levels with an "Update near-duplicate groups" button; the freeze result reports items pulled in as near-duplicates, and the item panel shows the near-duplicate group.
- Ingest policy page (`/settings/ingest-policy`): an "Ingest profiles" list (`GET /ingest_profiles`) marks the active profile and activates another (`POST /ingest_profiles/{name}/activate`). A refused activation shows the served message and each served issue (`detector_model_not_ready`, `detector_model_unusable`, `triton_unreachable`) verbatim; "Activate anyway" appears only when the served report says `force_allowed`. A successful activation re-reads the active-profile card; a failing follow-up read is reported as that, never as a refused activation. A 404 or any 409 refusal re-reads the stale list, and only the newest list read is kept. Each button is named for its profile ("Activate yolo-large"), a refusal is an alert that takes focus, warnings are announced through a status region, focus lands on the newly active row, and the in-flight button stays focusable with `aria-disabled` (#440).
- Search by image (#402): a "Search by image" control on `/clusters` takes a dropped or chosen picture, optionally with a region dragged on its preview, and lists the crops nearest to it through `POST /search/image`. A Crops / Regions switch next to the search box applies to text, "More like this" and picture search; with Regions each result names the region that matched (`region b2`, marked stale when its vector predates a move of the box).
- "More like this": a crop card action (cluster and search grids) and a link in the review pane open `/clusters?similar_to=<crop id>`, which lists the crops nearest to that crop through `GET /search/similar`. A crop with no vector shows the served refusal; the control is absent when semantic search is not served. The axe check covers the results page, the cluster page action and the review link.
- Label operations page (`/label-ops`): the project's recorded bulk labels and moves from `GET /label_ops` (newest first, Load older pages through the served `next_after` to the end of the kept history), a detail dialog with the served fields and last undo pass, and undo as a served dry run first (restored, kept, conflicts) with Confirm as a separate step. Served refusals show verbatim; empty and error states have Retry. nginx gives `label_ops` routes a 600 s read timeout.
- Thumbnail tiles and the review crop pane show a "Source not mounted" or "Image file missing" state with the served source root alias and message when the backend answers `source_missing`, instead of only dimming the tile.
- Optional HTTP basic auth in the nginx container (`OP_CROPWRIGHT_BASIC_AUTH`, htpasswd file mounted read-only; `/nginx-health` stays open). The entrypoint-sandbox tests now map the new `auth.d` directory like `gateway.d`.
- Auto-label loop panel on `/clusters`: a served dry run (clusters, eligible items, root-level cost, budget fit) before a start, then live status, VLM and audit budget meters, per-level counts, totals, the second-opinion result (or that it was off), cancel and resume, the node table with votes and member crops, and a two-step rollback (served dry run, then confirm), whole or per node. The panel is absent when the backend does not serve `/assist/loops`. It has no pause button and no event log because the API serves neither. The axe check covers its plan, finished and live states.
- Cluster list: the sort and filters are the server's. The toolbar renders the served sort options and flag vocabulary and filters by dominant class, detector class, size range, validation state, flags and needs review; the choice goes out as query parameters, lives in the URL and in session storage, and "Clear filters" resets it. Cards show the detector's top class with its share and mean confidence, the validation state, the review count (per-tab counts as the tooltip) and the flags (served label, served description as tooltip). A truncated list says so; load and error states have a Retry.
- Cluster page: facet chips from the served facets (detector class, validation, review tab, detector-confidence band, each with the served count; label-source options carry their count) that send the matching crop-list parameter, and a sort by detector confidence. The panel folds on a narrow screen.
- An axe-core accessibility check in the stubbed e2e suite (`e2e/stubbed/test_a11y_axe.py`) on projects, clusters, cluster detail, review, classes, settings, prompt packs and open-vocab sets; it fails on any violation.
- Capture-date filter: "Taken from" and "Taken to" in the shared item filter (review, clusters and the Map page) send `taken_from` and `taken_to`; the URL, the filter chip and "clear" carry them, and the review tabs show the inputs only when the tab serves the filter.
- The pre-commit hooks run prettier, eslint (staged files) and knip (the whole project) on `frontend/`, and the Playwright e2e and docs-screenshot Python is linted by ruff.

### Changed

- Clusters have no sub-clusters, core cut line, purity or kind on the wire, so the cluster detail view and cards no longer show them; excluded items stay in their cluster; labeling an item no longer moves it to another cluster.
- Auto-label no longer takes the clustering parameters (`train_clusters`, `recluster_unvalidated`, `gate_*`, `n_clusters`); clustering has its own run panel.
- Settings save (`PUT /settings`): sends the `revision` read from `GET /settings` as `expected_revision`, adopts the new revision from the response, and on a 409 `revision_conflict` re-reads the record before reporting that nothing was saved.
- The label-operation dialog no longer shows the "members not recorded" notice: every operation records its members, so `members_known` is gone from the wire and the UI. Label operations may have the kinds `assist_loop_propagate` and `assist_loop_review`, and their ids are UUIDs.
- Dev dependency bumps within their ranges (the closed Dependabot group #474, regenerated with `npm update`): vite 8.3.6, vitest 5.1.0, eslint 10.14.0, eslint-plugin-svelte 3.24.0, globals 17.14.0, knip 6.44.1, svelte-check 4.7.8, tailwindcss and `@tailwindcss/vite` 4.3.4. TypeScript stays on 6.0 and jsdom on 30.x.
- Dev dependency bumps (dependabot #433, re-applied by hand): `@sveltejs/adapter-static` 4.0.1, `@sveltejs/kit` 3.1.1, `@types/node` 26.6.6, `knip` 6.44.0; the `node` and `nginx-unprivileged` image digests (#423).
- Ingest policy page (`/settings/ingest-policy`): the per-project "Detector override" section is removed, because the backend no longer serves `IngestPolicy.detector` (#366). The page shows the project's active ingest profile read-only (`GET /ingest_profiles/active`) with a pointer to the ingest-profile docs; the detector is now chosen by activating an ingest profile through the API. `ConfigAxis` gains `ingest_profile`, and the detector contract tests are pinned to the new `IngestPolicy` shapes.
- The cluster list no longer sorts or narrows on the client and no longer fetches thumbnails one request per card: the first screen is one list request that also carries its thumbnails, and each further window is one more. The "Unlabeled only" toggle is gone (use the validation and dominant-class filters). Readers of `label_purity` moved to `label_agreement`.

### Removed

- The dedup threshold of the exports and the methods entries, the region cluster, refine and status calls, and the cluster refine call.
- The classes page "Sync to OpenSearch" button and its client call: the class registry is stored in PostgreSQL and the route is gone.

### Fixed

- Map page: the production build now ships the MapLibre worker (imported with `?url` and set through `setWorkerUrl`); before, `maplibre-gl-worker.mjs` was missing from the built app and the map never started. The cell popup text is readable on its light background.
- `/export` takes its source chips from the same stats request as the class table, so Refresh updates them (it used to make a second raw request that never re-ran).
- The diverse review page loads its items with one `GET /crops?ids=` request instead of one request per item.
- Links to another project preload on tap, not hover, so hovering no longer binds that project in the background.
- The event streams follow the server's replay protocol: a browser reconnect resumes from `Last-Event-ID` with nothing to do, and the keymap and the pack, region-profile, open-vocabulary and VLM pages re-read their state only after a server `reset` or when the client had to open a new stream; an editor with unsaved edits flags the change instead of replacing the draft.
- The scores, projection, probe, diverse-selection and combine pollers keep following a queued, paused or cancelling job, and read `completed_with_errors` as done and `interrupted` as failed (a queued job used to read as finished).
- The single-class export's near-duplicate checkbox did nothing; both exports now send `collapse_near_duplicates`.
- `/projects` at phone width: the table becomes stacked rows (counts under the project, actions below) instead of needing sideways scrolling to reach Embedded and the Open/Edit/Archive buttons. The count labels are real text ("Images 0"), not CSS-generated content that read as "Images0".
- Ingest policy page: with no active ingest profile the card now says ingest uses the deployment's default detector (naming it from `GET /ingest/config`) instead of claiming ingest is refused (#411).
- Search by image popover on `/clusters` opens under its button at phone width instead of pinned to the top of the viewport over the header.
- The live e2e tier (`npm run test:live`) accepts basic-auth credentials through `OP_CROPWRIGHT_LIVE_USER` and `OP_CROPWRIGHT_LIVE_PASSWORD_FILE`.
- Auto-label loop: the budget stop now says clusters it could not cover were left not visited, and each not-visited cluster row states which budget could not cover it, with the sentence the backend serves in `reason_message` (#411).
- Auto-label loop run view: a loop that stopped because every VLM call of a node failed shows the served `vlm_failed` reason and error, and offers Resume for that case only (other failed loops stay non-resumable) (#286).
- The assist-run dialog and the auto-label loop panel kept Start enabled for a moment after the form changed, while the shown dry run still answered the old settings. Start now waits until the dry run for the current settings has arrived.
- An unknown URL shows a not-found page instead of the "Something went wrong / Reload" prompt.
- A thumbnail the server cannot serve shows a dimmed empty tile instead of spilling its alt text across the cluster grid.
- On search results the cluster badge no longer runs under the MATCH chip.
- Accessible names for the settings axis selects and the class table's group select, hotkey input and actions header; the bake-off page no longer nests a second `main`; the review page has an `h1`.
- Dim text and the labels on filled buttons and the LIVE badge meet WCAG AA contrast.
- The blocked-start screen no longer repeats its title as the reason.
- A project that is still building opens by itself once it becomes selectable.
- `/projects` no longer probes a combine job id on every load (a logged 404); "Combine projects…" is always offered because the backend always mounts the combine router.
- A crop card in the cluster grid is a container with one select button (the thumbnail) and sibling action buttons, so no interactive control nests inside another; the class list in the sidebar no longer inherits a list-item role on its buttons; every empty table header (scores, prompt packs, region profiles, open-vocab sets, VLM tables, config, deprecated classes) has a visually hidden label.
- After a bulk assign on a cluster page the grid and the footer count are re-read from the server, so the footer no longer reads `60 / 3 listed`.
- The review page shows the `Proposed` row only when the server served a proposal.
- One timestamp format everywhere (`YYYY-MM-DD HH:MM:SS UTC`, as on Settings): the dashboard's clustering run and export finish, the export page's last run, the combine job's start and finish, and the ingest sources' poll and scan times.
- The default search hint is short enough not to be clipped on a phone-width screen.
- The cluster list's badge lookup for search results no longer asks for a zero-size representatives window (the server refuses it).
- The docs screenshot seeding binds a project (`--project`) like the other scripts.

## [0.6.0] - 2026-10-16

### Highlights

Cropwright 0.6.0 adds **Assist…** (send a crop, a box, a selection, a cluster or a sub-cluster to the VLM, review the proposed label and apply it explicitly), a bulk-ingest panel with Preview, a sources panel for S3 buckets and watched folders, detection-only ingest settings, and a tidier, split-by-concern codebase with one accessible dialog component.

### Upgrade notes / behaviour changes

- The container reads `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (were `CROPWRIGHT_*`); a container started with an old name set exits with the new name in the message. `OP_CROPWRIGHT_IMAGE`, `_BIND_ADDRESS` and `_PORT` are the compose-side names.
- The "Run VLM on cluster" dialog and the cluster page's "Run VLM" are replaced by **Assist…**, which needs a backend with `/assist/runs` (0.6.0).
- `scripts/capture_docs_screenshots.py` requires `--public-projects`.

### Added

- The sub-cluster tabs on the cluster page list the ids the server serves on the cluster card (`subcluster_ids`), so a sub-cluster whose members are not on the loaded page still has its tab. The assist dialog has an **Agreement needed** field (`min_agreement`) for a cluster classify run: the server's default shown, the contract's 0.5 to 1.0 range.

- The audit queue shows, on each drawn crop, the machine label and its source the crop carried when it was drawn (`audit_label_name`, `audit_label_source`, now on the item wire, #166).

- **Assist…** on the cluster page (the cluster or the open sub-cluster, or the selected crops), on one crop's details
  panel, on one box in `/review`, and on Matching items (a filter): a dialog that posts one assist run
  (`POST {prefix}/assist/runs`). It offers what the VLM sees (selected, all members, a seeded representative sample with
  size, seed and spread), the actions (classify, attributes, verify, segment, with the segmenter's verify choice), the
  VLM endpoint (with the external-endpoint acknowledgement) and the prompt pack. Each change re-asks the server for a dry
  run and shows its counts (members sent, estimated VLM calls, strata, what was left out, the endpoint and pack pinned) or
  its refusal verbatim; Start run stays disabled on a refusal. The run is followed to its end, including `waiting_region`
  for a segment run, with the served result counts; Cancel run stops it.

- The newest label proposal for the viewed cluster or sub-cluster is a folded line above the grid and opens a proposal
  card: the proposed class, the agreement and gate, the votes, new-class names (with Add class…), attribute suggestions
  marked "not labels", a stale banner from the served `scope_now`, and **Apply {class} to {N} members**, the explicit
  button, with the server's dry-run count first. The backend's `scope_changed` and `class_not_in_registry` refusals are
  shown as served, and the override is offered only after the refusal.

- Attribute chips (`assist.attributes`, per box `assist.boxes`) on the crop card, the details panel and `/review`, dashed
  and labelled "VLM suggests"; "VLM said: {class}" when the VLM's answer differs from the item's class.

- The VLM scope panel on Settings has a **Region verification** choice (`region_verify`: verify with the VLM, or accept
  without a VLM).

- Wire types `types_assist.ts`, `api_assist.ts` and the contract test `assistContract.test.ts`; the item wire's `assist`
  object; `cluster_subid` on the item filter and the reprocess filter; `assist` and `attributes` in the pack test calls.

- The ingest-policy page offers the `none` embedding mode (detection only: no vector of any kind) and a
  "Cluster automatically" checkbox (`clustering.automatic`), both written to the policy the backend serves.

- The Bulk ingest panel has a **Preview** button: it asks `POST /ingest/bulk/preview` what the folder or
  manifest holds and shows the served file count, bytes, extensions, image-size sample, skipped entries
  and the estimated time and index size with the measured figures behind them. A capped scan is marked
  "partial" (every figure a lower bound); pressing the button again while it scans cancels it.

- `/ingest` has a "Bulk ingest (folder or manifest)" panel, shown with the server-path ingest it sits beside: start a
  run over a folder or a manifest the backend has mounted, follow served progress (counts, speed, time left,
  seconds per stage), cancel, resume, and read the failed images with their reasons. Everything shown and every
  allowed action (`can_cancel`, `can_resume`) comes from the backend's `/ingest/bulk*` routes.

- `/ingest` has a "Sources (S3 buckets and watched folders)" panel: list, create, edit and remove sources (S3
  bucket and prefix or a server folder; poll interval, cron schedule, webhook), **Run now** and **Retry** for
  objects that gave up. Counts, trigger times, the webhook path, the last run, failures, `can_run` and the
  `blocked_reason`/`blocked_message` are served by `/ingest/sources*`; the panel renders them and refreshes after the
  served `poll_after_s`. No credential is entered or shown.

### Changed

- The sub-cluster tab asks the server for the sub-cluster (`GET /crops?cluster_subid=`) instead of filtering the loaded
  page, so a sub-cluster larger than a page is shown whole. The tab list is the sub-clusters seen while the whole cluster
  is shown.

- The dashboard's quick action links to the clusters (where Assist runs) instead of opening a "Run VLM on cluster"
  dialog.

- The docs screenshot capture (`scripts/capture_docs_screenshots.py`) now requires `--public-projects` and
  refuses any project outside that list, and refuses pages that list every project while the backend holds
  another project, so a capture can never show private data.

- **BREAKING**: the container reads `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (were `CROPWRIGHT_*`), and `docker-entrypoint.sh` exits 2 at
  start while a retired `CROPWRIGHT_*` name is still set. The browser-side `window.__CROPWRIGHT_*__`
  globals are unchanged. `.env.example` and the README drop the container-name variables only the
  removed standalone compose used.

- The oversize frontend files are split by concern, with no behavior change. `lib/api.ts` is the HTTP core and
  the calls live in `lib/api_<domain>.ts` modules (`api_errors`, `api_projects`, `api_review`, `api_clusters`,
  `api_train` and the rest); `lib/types.ts` keeps the core entities and the rest are `types_<domain>.ts`. The
  review, train, export, clusters, cluster detail and classes pages are thin pages over controllers in
  `lib/<area>/*.svelte.ts` and components in `lib/components/<area>/`; `CropMetaPanel`, `KeymapCard`,
  `TrainForm`, the slot-config parser and the slot gallery controller are split the same way, the e2e
  `conftest.py` is a set of `e2e/harness/` plugins and `capture_docs_screenshots.py` is the `docs_screenshots/`
  package. Oversize test files are split by behavior with the same test cases.

- Every dialog is the one shared `Modal` component: `role="dialog"`, `aria-modal`, an accessible name, focus
  moved in on open and trapped while open, Escape and a click on the dimmed backdrop close it, and focus returns
  to the control that opened it. The 28 hand-rolled dialogs and their `a11y_click_events_have_key_events`
  suppressions are gone; the lightboxes in the card and the embedding plot, and the keymap save and reset
  confirms, now also close on Escape and carry a name. A scan test fails on a hand-rolled dialog.

- Durations read `1h 05m`, `5m 03s` or `42s` on every panel (dashboard ETA, training ETA, auto-label elapsed and
  ETA, bulk ingest); the dashboard no longer prints minutes alone or days, and the training ETA now shows
  seconds. One byte formatter (`/projects` heap size now reads B, KB, MB, GB or TB like the combine pages) and
  one time-of-day formatter replace the copies; the bake-off run list shows its start time as UTC
  (`2026-09-24 21:13:41 UTC`) like the other served timestamps. All formatters live in `src/lib/format/`.

- The three server-event subscriptions (project events, scoped events, pipeline events) share one open,
  backoff and reconnect helper; behavior is unchanged and now covered by tests.

- The `$lib`, `$components`, `$stores` and `$contracts` import aliases are configured in `vite.config.ts` and
  `tsconfig.json` instead of the deprecated SvelteKit `alias` option; the build no longer prints the
  deprecation warning, and CI fails if it comes back.

- `frontend/CLAUDE.md` is cut from 3,104 to about 300 lines of current rules (history lives here).

- Dead code removed: 46 exports no other file used are now file-local, an unused declaration file and the `tslib`
  dev dependency are gone, and `knip` runs in CI to keep it that way.

- `ProjectCounts.images` and `.items` are `number | null` (the API serves `null` when OpenSearch could not be counted); the project list already renders `null` as an em dash.

- Work-package ids and history names are gone from comments, JSDoc and test titles in `src/` and `e2e/`,
  and the route tests under `src/routes/p/[project]/` are named by what they test (for example
  `reviewDismissedPanel`, `clusterPurityDisplay`, `servedTrainingCohorts`) instead of by the pass that
  wrote them. Same 4,575 tests; no rendered change.

- `scripts/capture_docs_screenshots.py` gains states for the sources panel and the bulk-ingest panel (idle, running, failures), the ingest
  policy page, a project with its VLM off, the audit page, a cluster page, the dataset imports list and the prompt-pack,
  region-profile and open-vocabulary lists. `scripts/docs_screenshot_fixtures.py` gains `bulk` and `vlm-off` to set up
  throwaway `cwlife-*` projects for them.

### Removed

- Standalone-repository leftovers: the release scripts (`scripts/release.sh`, `scripts/release/`,
  `scripts/release-smoke.sh`), the frontend's own compose files, pre-commit config, diagram and GIF scripts,
  and its own `SECURITY.md` and `CONTRIBUTING.md`. The Cropwright image ships through the repository's
  `scripts/release/build_and_publish.sh`; the README and docs point at the root files.

- `runVlmOnCluster`, `pollAutoLabelJob` and `getAutoLabelJobStatus`, the dashboard's "Run VLM on cluster" modal and the
  cluster page's "Run VLM" button: the backend deleted its per-cluster label route; an assist run replaces it.

### Fixed

- At narrow widths the top navigation wraps onto a second row, so Export, Models, Train, Bake-off and Settings are reachable without scrolling a clipped strip.

- The dashboard "Run VLM Labeling" action becomes a link to the Models settings ("activate a VLM first") when the backend serves the project's VLM source as `off`, instead of a ready primary button.

- Model titles on the Models page wrap instead of truncating.

- Ingest policy cost preview marks its figures as belonging to the previous policy while a new preview is computed (a large project takes seconds), instead of showing stale numbers as current.

- A project with no classes says "No classes yet" on the Classes page and "No classes in this project yet" on Export instead of "No classes match this filter" and "ingest some data first".

- Removed the internal "Plan §B4" reference from the test-holdout texts.

- At 430 px the Settings page selects (long option text) and the Review sort button no longer widen the page, and served filter fields wrap instead of overflowing when "More filters" is open.

- Review, multi-box tabs: after Tab moved to the next box, the response of the previous accept or reject re-seeded the
  controller and snapped the selection back to box 1, so a fast `R`, `Tab`, `Y` accepted the wrong box. A re-seed of
  the same crop now keeps the selection (clamped to the boxes that remain).

- Infinite-scroll grids (`createPager`) stop requesting pages after three in a row add nothing. A server whose
  `total` outruns what it serves (it still counts a crop just moved out of `/clusters/[id]`) made the scroll
  sentinel fetch pages without end.

- Stubbed e2e suite: a key pressed right after a write's response met the app before it had recorded the undo entry
  ("Nothing to undo", then a 45 s `expect_response` timeout), and a boot chunk fetched with `socket hang up` was not
  retried. The tests now wait for the app's own signal (the success toast) and the harness retries both spellings
  of a closed keep-alive socket.

- Stubbed e2e suite: the project-switch test judged "requests to the previous project" by an index into the stub's
  answered list, which counted requests sent before the switch; it now listens to the requests the page sends. The
  harness gains `E2E_CPU_THROTTLE` to run the suite as a slow runner would, and its docstring states the stability
  rules.

- `/clusters` semantic search no longer throws `each_key_duplicate` (and re-requests `/search/text` in a loop)
  when the backend serves one crop id more than once: the first, best-ranked hit per id is kept.

- At 430 px the ignore-reason menu on `/clusters/[id]` opens inside the viewport, the `/train` past-runs table keeps a
  readable Name column (the table scrolls sideways instead), and the `/clusters` error state shows no count.

- A per-box accept or reject key (`y`/`r`) pressed while the previous box write is still in flight is applied in
  order instead of being silently dropped; this was the cause of the intermittent
  `test_per_box_accept_and_reject_keys_patch_immediately_without_removing_from_queue` CI timeout.

## [0.5.0] - 2026-10-09

Cropwright joins the OpenProcessor repository as `frontend/` and from here on is versioned with
the monorepo: this release is 0.5.0, not 0.1.2, and requires OpenProcessor 0.5.0 (the earlier
standalone 0.1.x numbering ends at 0.1.1). Its image is built from `frontend/Dockerfile` by the
repository's release flow and pinned in `images.lock`.

### Added

- The served pack schema gains a `detector_hint_min_confidence_pct` row with `kind: "int"` (the optional per-item detector-name hint, 0 = off). The pack editor shows an unknown kind read-only and saves it unchanged, so the value round-trips; `PackSchemaField.kind` lists `int`.
- Gateway mode: with `OP_GATEWAY_SUBPATHS=true` the entrypoint installs
  `nginx-gateway.conf`, which proxies `/grafana/`, `/prometheus/`, `/dashboards/` and
  `/mlflow/` to the compose services (bare service names only, overridable with
  `GRAFANA_UPSTREAM`, `PROMETHEUS_UPSTREAM`, `DASHBOARDS_UPSTREAM`, `MLFLOW_UPSTREAM`),
  with the websocket upgrade for Grafana Live. No ports are hardcoded in the app.
  With the switch off those four paths answer 404 instead of the app shell, and an
  `https` `X-Forwarded-Proto` from an outer TLS proxy is kept on the gateway locations.
- Label confirmation (#119): a VLM label is a suggestion until a human validates it.
  - `/settings` has a **VLM scope** panel (`GET/PUT /vlm/policy`): the four served scopes
    (everything, uncertain only, cluster representatives, off), the knobs each scope reads
    (confidence limit, representatives per cluster, random sample fraction, crops per day),
    a save that sends the revision it read, and Reload / Keep my edits on a 409.
  - A crop card, the item detail and `/review` show the detector's own class and score
    beside a VLM-sourced label, and the label source reads "VLM suggestion",
    "Human-confirmed" or "Auto-validated" (from the served source role and the validated flag).
  - `/review` has a **Detector Disagreements** tab, offered only while `GET /review/tabs`
    serves it (label and description as served); a `?tab=detector_disagreements` link
    against a backend without it falls back to All with the usual notice.
  - `/audit` (new route and nav link): draw a stratified sample of machine-labelled crops
    (`POST /audit/start`), see the served detector and VLM precision per class with Wilson
    95% intervals and the `insufficient_sample` flag, the confusion matrix, the outcome
    counts and the queue of crops waiting for a human label (each links to `/review`).
  - `/export` says how many of the crops are validated and that only validated crops are
    exported; `/dashboard` says labels are not ground truth and names the VLM row "VLM suggestions".
- The item wire carries `detector_class_name`, `detector_class_id` and `detector_confidence` (the detector's own class, kept next to the VLM or human label); `RawCrop` and the test fixtures list them.
- The frontend moved into the OpenProcessor repository with its history (OpenProcessor #85). Its tests read the repository's generated `contracts/` directory instead of a vendored copy, and the Cropwright documentation is a section of the one docs site (`docs-site/`).

### Changed

- The region-profile body and schema no longer carry `ocr_det_model`, `ocr_det_version`,
  `ocr_det_input_size` or `ocr_det_prob_floor` (OpenProcessor #181), and `choices_from`
  no longer offers `ocr_det_models`; fixtures and the contract pin follow. The
  read-only OCR detector list in the vocabulary panel is unchanged.
- Moved to SvelteKit 3 and `@sveltejs/adapter-static` 4 on TypeScript 6. SvelteKit
  options now live in `sveltekit.options.js` and are passed to the `sveltekit()` Vite
  plugin; `svelte.config.js` is gone. `goto` options use `replace` and `reset: false`
  in place of `replaceState` and `keepFocus`.
- `projectHref` and `switchProjectHref` return `string`, which is what SvelteKit 3's
  `resolve()` accepts for a path built at run time.
- `tsconfig.json` extends `$app/tsconfig` (SvelteKit 3 no longer writes `.svelte-kit/tsconfig.json`) and
  lists its sources explicitly, so root config scripts are not type-checked.
- Dropped the `cookie` override; SvelteKit 3 depends on the fixed 2.x line.

### Fixed

- The VLM scope panel's "Cluster representatives" text no longer says the rest keep their cluster membership: a labeled representative moves to its class cluster, and the next members are not picked in its place (#192).
- The VLM scope panel's "Uncertain only" copy says what the selector does: crops whose detector confidence is below the limit or was not recorded (OpenProcessor #195).
- No page overflows horizontally at 430px (#184). The project top bar wraps to two rows below 768px (logo, project switcher, Resources and the API chip on the first, the scrolling nav strip on the second; the wordmark and breadcrumb are hidden below 640px). `/review`'s tab strip and queue counter wrap the same way, so the tabs are no longer squeezed. On `/projects` an `sr-only` table header escaped its scroll container and widened the page; the container is now positioned so it clips it. New stubbed e2e `test_narrow_viewport_430.py` asserts no horizontal overflow at 430px on every project route and `/projects`.
- nginx uses `absolute_redirect off`, so redirects no longer point at container port 8080.
- A long project display name no longer widens `/projects` at 430px (the "Open <name>" header link truncates) and the project switcher is capped at `min(16rem, 55vw)`; the 430px e2e now uses a long display name and slug (#274).
- `scripts/capture_docs_screenshots.py` no longer aborts after the first image when `--out` is outside `frontend/` (it printed the path with `relative_to`, which raised `ValueError`).

## [0.1.1] - TBD

Adopts the OpenProcessor 0.4.1 API.

### Changed

- Promote to Triton runs as a background job: the dialog follows the served
  phases (exporting, loading, building, warming), shows failures with their
  status, and re-opens on a running promote after a reload.
- Cluster cards read `label_agreement` for label quality; `purity` stays
  geometry-only.

### Added

- Proposal denylist (case-insensitive glob patterns) in the prompt-pack editor.
- Model delete shows the served reason when the model is the project's ingest
  detector (or the check is unavailable) and offers a confirmed force retry.

### Fixed

- Boxes line up with the image in the box editor and the crop detail modal.

## [0.1.0] - TBD

First public release. Cropwright takes you from raw images to a trained
detector without labeling one box at a time: clusters and a
vision-language model do the bulk labeling, you confirm at keyboard speed,
and export, training, model comparison and promotion happen in the same
app. It is the human-in-the-loop frontend for
[OpenProcessor](https://github.com/davidamacey/OpenProcessor), has no
database of its own and requires a running OpenProcessor backend.

### Added

- **Dashboard** (`/dashboard`): live dataset stats, recent labels, "Run
  Clustering Now" with stage progress, and an optional per-class VLM
  assist scope when the backend advertises a prompt pack.
- **Ingest** (`/ingest`): chunked browser upload of files and folders with
  pause, resume and cancel, duplicate pre-filtering, per-file results with
  stable error codes, an optional server-path batch mode, ingest status by
  source, a region-drain panel and a clustering handoff gated on the
  served "drained" verdict.
- **Clusters** (`/clusters`, `/clusters/[id]`): cluster cards with served
  cohesion and tiers, semantic and OCR-text search, an Ignored bucket with
  restore, an optional embedding-plot lasso, and a triage grid with
  pointer-based drag and drop, bulk operations, VLM accept/run, AHC refine,
  a strategy bar (sort, score chips, diverse overlay) and undo.
- **Review** (`/review`): keyboard-driven queues (All, Uncertainty, Model
  Disagreements, Classifier Blind Spots, New Class Proposals and a region
  tab), preset chips, served per-tab filters, deep links, served
  empty-queue reasons and a fuzzy class picker.
- **Classes** (`/classes`): add, rename, merge, deprecate and restore
  classes, per-class hotkeys with server-served reserved keys, and bulk
  resolution of VLM-proposed new classes.
- **Export** (`/export`): balance and trainability gaps, test-holdout
  freeze, YOLO export with served image/object/split counts and
  downloadable registry artifacts.
- **Train** (`/train`): preflight, launch, live progress and log, finished
  run results (test-split evaluation, lineage, MLflow link), promote to
  Triton with the served gate report, reproduce, probe predictions and a
  training-cohorts preview.
- **Bake-off** (`/bakeoff`): compare trained and baseline models on
  evaluation datasets in a model × dataset matrix with ranked and
  per-class results (present only when the backend mounts it).
- **Models** (`/models`) and **Settings** (`/settings`): inference-service
  status with gated unload (an optional model that isn't installed reads
  "optional · not installed", not a warning), deployment-wide curation
  defaults, and curation-score computation.
- **Domain-agnostic annotation slots**: the region feature is synthesized
  from the backend's served region profile; deployments can add or
  customize slots with a validated tier-2 `annotation-profiles.json`
  (examples under `examples/annotation-profiles/`).
- **Vendored API contract** (`contracts/openprocessor/`) with tests that
  fail on a backend wire rename.
- **Tests**: vitest unit and component tests, a fail-closed stubbed
  Playwright suite (`npm run test:e2e`), an env-gated read-only live tier
  (`npm run test:live`) and mutation testing (`npm run test:mutation`).
- **Docker image** `davidamacey/cropwright`, multi-arch (`linux/amd64`
  and `linux/arm64`): multi-stage build on Node 26, nginx running as
  non-root (uid 101) on port 8080 from an exact-pinned
  `nginx-unprivileged` base, runtime-configurable API prefix and
  upstream.
- **Pull-based install**: `docker-compose.yml` only pulls the published
  image, so running Cropwright needs just that file and a `.env`, no
  clone. `CROPWRIGHT_TAG` pins a version; building from source uses the
  `docker-compose.build.yml` overlay.
- **Release pipeline** (`scripts/release.sh`): staged and resumable
  (preflight, verify, build, scan, smoke, tag, publish, finish), building
  both architectures, scanning each with Trivy and smoke-testing each
  image before a single multi-arch publish with an SBOM.
- **Documentation site** (`docs-site/`, Docusaurus): quick start, a guide
  per page, configuration, operations and developer docs, interactive
  Archify architecture diagrams, a roadmap, and screenshots plus a
  walkthrough GIF captured from public sample data (COCO val2017 and Open
  Images).

### Security

- **The curation API has no authentication.** Anyone who can reach the
  Cropwright origin can label, ingest, export and train. Run it only on a
  trusted network or behind an authenticating reverse proxy; never expose
  it to the public internet. See [SECURITY.md](../SECURITY.md).
- nginx sends X-Frame-Options, X-Content-Type-Options, Referrer-Policy and
  Permissions-Policy on every response and does not reveal its version.
- The container drops all capabilities and sets `no-new-privileges` in
  the provided compose file; CI workflows run with read-only
  permissions.

[Unreleased]: https://github.com/davidamacey/OpenProcessor/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/davidamacey/OpenProcessor/releases/tag/v0.1.0
