# The two public photos of the converters' reference checks

`000000001584.jpg` (a street scene with a bus and readable text, used by the detector, OCR and embedding checks) and
`000000011051.jpg` (two frontal faces, used by the face checks) are Microsoft COCO 2017 validation images
(http://images.cocodataset.org/val2017/, ids 1584 and 11051), copied unchanged from there. They are in the export
image so a promote or a conversion runs with no network: the converter's check used to fetch them on first use, and
an export worker with no route to the internet failed a native promote closed.

## Per-image licence and source

COCO does not own the images: they are Flickr uploads, each under the Creative Commons licence the uploader chose. The
licence and the Flickr URL below are the `license` and `flickr_url` fields of each image's entry in COCO's
`annotations/instances_val2017.json` (`annotations_trainval2017.zip`, read on 9 Dec 2026), with the licence names from
that file's `licenses[]`. The author is the uploader named on the Flickr page.

| File | COCO id | Licence (COCO `license` id) | Flickr URL (as COCO lists it) | Author |
|---|---|---|---|---|
| `000000001584.jpg` | 1584 | CC BY-NC-ND 2.0, Attribution-NonCommercial-NoDerivs (3), http://creativecommons.org/licenses/by-nc-nd/2.0/ | http://farm8.staticflickr.com/7407/9165185795_3ed7135b77_z.jpg | not recoverable: the Flickr photo page (id 9165185795) no longer resolves and COCO records no author |
| `000000011051.jpg` | 11051 | CC BY-ND 2.0, Attribution-NoDerivs (6), http://creativecommons.org/licenses/by-nd/2.0/ | http://farm4.staticflickr.com/3155/3281278459_15063a4662_z.jpg | Jeffrey Smith (Flickr "JSmith Photo"), https://www.flickr.com/photos/jmsmith000/3281278459/ |

Both licences forbid derivatives, so the files are kept byte-for-byte as COCO publishes them; the non-commercial term
of the first is a restriction on every use of that file. Do not remove this notice, and name the author when a photo
is shown outside this repository's tests.

COCO (https://cocodataset.org, Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014): the annotations are
licensed CC BY 4.0 by the COCO Consortium.

No other use is made of the photos: they are inputs of numerical checks, never shown to a user.
