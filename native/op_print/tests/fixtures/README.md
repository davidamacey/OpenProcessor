# Fixtures of the print PDF writer

Three crop JPEGs, cut from public COCO 2017 photos the way the frame engine cuts a print crop: ImageMagick 6.9.12
`convert <photo> -gravity center -crop <w>x<h>+0+0 +repage -strip -colorspace sRGB -quality 90 -sampling-factor 4:2:0`
(baseline, 4:2:0, quality 90, no metadata). The photos are the three COCO images below whose licence is
"No known copyright restrictions" (the COCO annotation files' `license` field, Flickr's public-domain mark), so no
attribution is owed; the Flickr page of each is given for the record.

| File | Pixels | COCO image id | Flickr URL (as COCO lists it) |
|---|---|---|---|
| `crop_landscape.jpg` | 600 x 400 | 6562 (train2017) | http://farm3.staticflickr.com/2475/3681597769_6b53eed021_z.jpg |
| `crop_square.jpg` | 400 x 400 | 9018 (train2017) | http://farm5.staticflickr.com/4005/4268344221_1acd0a4291_z.jpg |
| `crop_portrait.jpg` | 340 x 425 | 49123 (train2017) | http://farm5.staticflickr.com/4034/4271578005_e0ee5ccb22_z.jpg |

COCO: https://cocodataset.org (images from Flickr; the dataset's annotations are CC BY 4.0). The tests only embed the
files in PDFs and compare bytes; no test reads a pixel.
