# The two public photos of the converters' reference checks

`000000206487.jpg` (a street scene with a bus, a car with a readable plate, a motorcycle and rider, used by the detector,
plate, OCR and embedding checks) and `000000286553.jpg` (two frontal faces, used by the face checks) are Microsoft COCO
2017 validation images (http://images.cocodataset.org/val2017/, ids 206487 and 286553), copied unchanged from there. They
are in the export image so a promote or a conversion runs with no network: the converter's check used to fetch them on
first use, and an export worker with no route to the internet failed a native promote closed.

## Per-image licence and source

COCO does not own the images: they are Flickr uploads, each under the Creative Commons licence the uploader chose. Both
photos here are CC BY 2.0, chosen because that licence allows redistribution and use with attribution. The licence and the
Flickr URL below are the `license` and `flickr_url` fields of each image's entry in COCO's
`annotations/instances_val2017.json` (`annotations_trainval2017.zip`, read on 9 Dec 2026), with the licence name from that
file's `licenses[]` (id 4: "Attribution License", http://creativecommons.org/licenses/by/2.0/). The uploader's name is not
recorded by COCO and the Flickr photo pages (ids 7686978996 and 4252543190) did not resolve to an owner when fetched, so the
author column says so.

| File | COCO id | Licence (COCO `license` id) | Flickr URL (as COCO lists it) | Author |
|---|---|---|---|---|
| `000000206487.jpg` | 206487 | CC BY 2.0, Attribution (4), http://creativecommons.org/licenses/by/2.0/ | http://farm9.staticflickr.com/8010/7686978996_27b7fdfdbf_z.jpg | not recoverable: COCO records no author and the Flickr page (photo id 7686978996) does not resolve to an owner |
| `000000286553.jpg` | 286553 | CC BY 2.0, Attribution (4), http://creativecommons.org/licenses/by/2.0/ | http://farm3.staticflickr.com/2710/4252543190_2e6b88828f_z.jpg | not recoverable: COCO records no author and the Flickr page (photo id 4252543190) does not resolve to an owner |

The files are kept byte-for-byte as COCO publishes them. Do not remove this notice, and name the uploader (look the Flickr id up
on Flickr) when a photo is shown outside this repository's tests.

COCO (https://cocodataset.org, Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014): the annotations are
licensed CC BY 4.0 by the COCO Consortium.

No other use is made of the photos: they are inputs of numerical checks, never shown to a user.
