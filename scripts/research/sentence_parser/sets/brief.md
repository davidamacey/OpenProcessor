# Sentence and question sets for the chapter 10 parser runs: the fixed brief

Written before any parser code. The sets are written by agents that have not seen the parser; their expected
parses are written by two other agents that read only this file, the vocabulary and the sentences.

## The library

`vocabulary.json` is one library: named people (`people`), places (`places`: countries, first-level regions,
towns, each with a key), cameras as (make, model) pairs (`cameras`, `make_forms`), `albums`, `keywords`, the 80
detector `classes`, and the `meanings`. The library's day is 2026-07-15 (a Wednesday); its home is in the
northern hemisphere. All text is matched folded: lower case, accents removed, every run of characters that is
not a letter or a digit is one word break.

## Chip rules (the readers of expected parses follow exactly these)

A sentence is a list of words. Find chips, longest run first (1 to 4 words), over the vocabulary below. A word
taken by a chip is not matched again. When two kinds claim the same words, the order is: date, person, place,
camera, album, keyword, class, meaning (the first kind wins; the others are not chips). A longer run beats a
shorter one of any kind (the album "Summer in Rome" beats the season "summer" and the town "Rome" inside it).
A trailing possessive `'s` after the last word of a chip belongs to the chip.

| Kind | A run matches when | The chip's `value` |
|---|---|---|
| `person` | it equals the person's whole name | the person id (`P012`) |
| `place` | it equals the name of a country, region or town | the place key (`country:IT`) |
| `camera_make` | it equals a key of `make_forms` | the folded make (the form's value, `fujifilm`) |
| `camera_model` | it is a prefix of the words of a camera model, or of the model without its leading make word when the model starts with the make's first word (`iphone 14` of `iPhone 14 Pro`; `eos r5` of `Canon EOS R5`); a single word under 3 letters, or `one`, `pro`, `max`, `plus`, `mini`, `mark`, never | the run, folded |
| `album` | it equals the album title | the album id (`A04`) |
| `keyword` | it equals the keyword, or equals it plus a final `s` or `es` | the keyword |
| `class` | it equals the class name, or plus a final `s` or `es` (`dogs`, `buses`) | the class name |
| `meaning` | it equals a meaning's name (underscore as a space), its label, or one of its phrases (plus a final `s`/`es`) | the meaning name |
| `date` | see below | `YYYY-MM-DD..YYYY-MM-DD` (both ends inclusive; one day: the same day twice) |

Dates (library day 2026-07-15). A year `1998` to `2026` alone or after "in": that calendar year. A month name
with a year: that month; without a year: the latest such month that has started on or before the library day
(`June` is June 2026, `August` is August 2025, `July` is July 2026). A full date (`5 June 2018`, `June 5th, 2018`):
that day. Seasons are meteorological: spring March to May, summer June to August, autumn September to November,
winter December to February; `summer 2019` is June to August 2019; `winter 2021` is the winter that begins in
December 2021; `last summer` is the latest summer that has ended (2025); `last winter` is Dec 2025 to Feb 2026;
`this summer` is June 2026 to August 2026. Relative: `yesterday` 2026-07-14; `N days ago` that one day; `last
week` Monday 2026-07-06 to Sunday 2026-07-12; `N weeks ago` the Monday-to-Sunday week that holds the day 7 x N
days before the library day (`3 weeks ago` is 2026-06-22..2026-06-28); `last weekend` 2026-07-11..2026-07-12;
`last month` 2026-06-01..2026-06-30; `N months ago` the calendar month that many months before July 2026;
`last year` 2025-01-01..2025-12-31; `N years ago` that calendar year. The words of the date (`in`, `last`, `3
weeks ago`) belong to the date chip. A year inside an album title is part of the album.

Two chips of one kind: person, class, keyword are all-of (two chips); place and camera are any-of (two chips);
a second date or album chip is not made: the first one is the chip and the second becomes an alternative (the
expected parse lists only the first, by position in the sentence).

`or`, `not`, `without`:

* `or` between two person chips: one chip `{"kind": "person_any", "value": [id, id]}`; the word `or` belongs to it.
* `or` between two place chips, or two camera chips: two ordinary chips; the word `or` is consumed (neither a chip
  nor a word).
* `or` between any other two chips (two classes, two keywords, a class and a place, ...): one chip
  `{"kind": "rule", "value": {"match": "any", "parts": [[kind, value], ...]}}`, parts in sentence order; the word
  `or` is consumed. The parts are not separate chips.
* `not X` or `without X`, X a chip (any kind): one `rule` chip with `"match": "none"` and one part; `not` or
  `without` is consumed. `not` or `without` before words that are no chip stays a word.
* `or` anywhere else is a word.

Words (`words`): the folded words of the sentence not taken by a chip and not in `little_words` of the
vocabulary, in order of the sentence. A meaning chip's words also stay in `words` (a meaning has no filter);
every other chip's words are removed from `words`. `little_words` that stand with no chip are dropped too.
Nothing else may vanish: every non-little word is in a chip or in `words`.

An expected parse is one JSON object per sentence: `{"id": "...", "chips": [{"kind": ..., "value": ...}, ...],
"words": [...]}`. Chips are listed in sentence order.

## Sentence set brief (for the writers)

You write what people type in a photo library's search box to find their pictures: short, lower or mixed case,
no punctuation fuss, 3 to 14 words, as a real person writes. Each line of the plan gives the things the sentence
must hold (a place, a time phrase, a person, a camera, a thing, a plain description, or a special case);
use the given words as given, put them in a natural sentence and do not copy the plan's order. Add nothing from
the vocabulary the plan did not ask for; plain words of your own are welcome. Cameras are written as people write
them (`my iPhone`, `the Canon`, `Fuji`). Output: one JSON object per line, `{"id": "<plan id>", "text": "..."}`.

## Question set brief (for the writers)

A question is a full request in natural language, as typed to an assistant ("show me the photos Anna and I took
in Italy last summer, not the ones from my phone", "find my favourite pictures of cats", "where is the picture of
the sign that says EXIT"). Same plan format; the plan may also ask for: favourite pictures, text that is written in
the picture (quoted), video or screenshot kinds, a nickname or misspelt name of a person (as given), a person or
street the library does not hold. 8 to 25 words. Same output format.
