# The two public photos of the converters' reference checks

`000000001584.jpg` (a street scene with a bus and readable text, used by the detector, OCR and embedding checks) and
`000000011051.jpg` (two frontal faces, used by the face checks) are Microsoft COCO 2017 validation images
(http://images.cocodataset.org/val2017/, ids 1584 and 11051), copied unchanged from there. They are in the export
image so a promote or a conversion runs with no network: the converter's check used to fetch them on first use, and
an export worker with no route to the internet failed a native promote closed.

COCO (https://cocodataset.org, Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014): the annotations are
licensed CC BY 4.0 by the COCO Consortium. The images are Flickr uploads that the Consortium does not own; each image
carries its own Creative Commons licence, the `license` id of its entry in `instances_val2017.json`
(`licenses[]` names Attribution, Attribution-ShareAlike, and the other CC terms). The two files are kept with that
attribution requirement: do not remove this notice, and name the Flickr author when a photo is shown outside this
repository's tests. The per-image author, licence and Flickr URL of ids 1584 and 11051 are read from the annotation file
(`scripts/datasets/fetch_coco_subset.py` writes them to an `ATTRIBUTION.csv`); they are not copied here yet.

No other use is made of the photos: they are inputs of numerical checks, never shown to a user.
