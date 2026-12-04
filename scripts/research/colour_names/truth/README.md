# Colour truth set (chapter 9, colour filter research)

Labels for the research of `scripts/research/colour_names/` (plan:
`docs/design/colour_naming_v2_plan.md`). Labels and file names only: no photo is stored here.

## The photos

The 12,000 photos are a set of COCO train2017 files (`000000000009.jpg` to `000000058753.jpg`),
the public set the chapter 9 kit ingested as library `c9r2-colour` for the colour row.
COCO's annotations are licensed CC BY 4.0; the images stay under the Flickr terms of their
owners (https://cocodataset.org/#termsofuse). This folder holds COCO file names and our own
colour labels, never an image.

## How the sample was drawn

`sample.json` maps a three-digit number to a file name: 600 files drawn with
`random.Random(9).sample(sorted(files), 600)` from the 12,000. They were shown to the annotators
as numbered contact sheets of 25 (5 x 5, each photo fitted in a 300 px cell, EXIF orientation
applied).

## The labels

Each annotator was a vision model working from the contact sheets alone, naming the colours
that are **prominent** in each photo, chosen only from the eleven served colours (black, white,
grey, red, orange, yellow, green, blue, purple, pink, brown). Of the 600 photos, 177 got one
colour, 419 two and 4 three.

| File | Photos | Annotator |
|---|---|---|
| `truth_j1.json` | 001-300 | first annotator |
| `truth_j2.json` | 301-600 | second annotator |
| `truth_j3.json` | 150 photos inside 001-375 | a third, independent annotator, only to measure agreement |

The format is `{"001": ["brown"], "002": ["white", "blue"], ...}`.

Photos per colour in the 600: black 104, white 169, grey 177, red 58, orange 47, yellow 22,
green 154, blue 80, purple 5, pink 14, brown 197.

Agreement of the third annotator with the first two (Cohen's kappa per colour, on its 150
photos): black 0.73, white 0.76, grey 0.77, red 0.78, orange 0.76, green 0.74, blue 0.78,
brown 0.76; yellow 0.39, pink 0.48, purple not measurable (0 and 1 photos). Yellow, pink and
purple appear in only 2 to 9 of those 150 photos: agreement, precision and recall are not
measured for them on this set. The research uses the first
judge pass on the product's own first 50 photos of those colours instead (see `evaluate.py`).

## Use

`evaluate.py` treats 001-300 as the tuning half (thresholds are searched there only) and
301-600 as the held-out half.
