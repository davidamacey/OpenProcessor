# The print PDF stack proven on a spike (RN12, chapter 12, 30 Nov 2026)

Four questions of chapter 12 (prints and books). First: does the stack of the chapter's interface (krilla for pages,
fonts and JPEG embedding; lopdf and xmp-writer for the PDF/X-4 identification; img-parts for the print JPEGs) write a
PDF that passes the eight rules of the interface? Second: what each print shop publishes, as the data of the four
profiles. Third: fonts and the output-intent profile, with licences. Fourth: week start and paper size by country.
Every external claim carries its page and the version or date the page showed.

Date 30 Nov 2026. Base `8061fa097` (`int/ch10`, lane branch `lane/c12-rn12`). Hardware: CPU only, no GPU, no
database, no Docker. 48 cores, 503 GB RAM; the host was shared, load average 23 to 28 during every timing below.
Rust 1.100.1 (`cargo --version`), `nice -n 19`, release build. The spike is throwaway (a scratch cargo project outside
the workspace); only this note is committed. Its sources, its PDF and the page renders are kept in
`artifacts_local/reports/lanes/RN12/` (gitignored; section "Reproduce").

## Setup

The spike pins exactly what `INTERFACE.md` section 7 names: `krilla =0.8.2`, `lopdf =0.47.0`, `xmp-writer =0.3.3`,
`img-parts =0.4.2`, plus `rustybuzz =0.20.1` (the version krilla's lock resolves). Test inputs, all public: four
COCO photos cut to slot aspect (640x480, 586x439, 566x425, 567x425 pixels, `coco_bench_2000`), one Wikimedia-sourced
high-resolution photo cut to 2,433 x 2,433 pixels (`commons_hires`), and for the load test 300 distinct crops of 4,000
x 2,667 pixels (2.1 to 3.6 MB each, 816 MB in all) cut from four of the twelve `commons_hires` photos at different
offsets. Every crop was cut like the engine's: ImageMagick 6.9.12 with `-strip -colorspace sRGB -quality 90
-sampling-factor 4:2:0` (the engine writes baseline, 4:2:0, quality 90, no metadata:
`engine/crates/frame_engine/src/branches/crops.rs:7-8,36-37`, `settings.rs:188`). The checker is a throwaway Python venv
(never the repository's `.venv`): pikepdf 10.18.3, pypdfium2 5.15.2, lxml 6.2.1, fontTools 4.69.1, Babel 2.19.0;
system poppler 24.02.0 and ExifTool 12.76 as independent readers.

Pages read this session (docs.rs pages are the pinned versions; the crate sources of the same versions were read in
the cargo registry, which is what docs.rs builds from):

| Page | Version or date shown |
|---|---|
| [krilla `SerializeSettings`](https://docs.rs/krilla/0.8.2/krilla/struct.SerializeSettings.html), `PageSettings`, `Image::from_jpeg`, `surface.draw_text`, `configure` (source) | 0.8.2 |
| [lopdf `Document`](https://docs.rs/lopdf/0.47.0/lopdf/struct.Document.html) (`load_mem`, `save_to`, `add_object`, `get_object_mut`) | 0.47.0 |
| [xmp-writer `XmpWriter`](https://docs.rs/xmp-writer/0.3.3/xmp_writer/struct.XmpWriter.html) | 0.3.3 |
| [img-parts `Jpeg`](https://docs.rs/img-parts/0.4.2/img_parts/jpeg/struct.Jpeg.html), `ImageICC` | 0.4.2 |
| rustybuzz 0.20.1 (source: `Face` derefs to ttf-parser 0.25.1) | 0.20.1 |
| [Prodigi technical guide](https://www.prodigi.com/blog/photo-books-technical-guide/) | published 5 Dec 2025, no update date |
| Prodigi [hardcover photo book set-up guide](https://www.prodigi.com/download/print-guides/hardcover-photo-book-print-guide.pdf) (PDF) | file created 28 Sep 2026 |
| Prodigi [hardcover photo book](https://www.prodigi.com/products/books-and-magazines/hardcover-photo-book/), [C-type prints](https://www.prodigi.com/products/prints-and-posters/photo-prints/c-types/) pages; [product portfolio](https://www.prodigi.com/download/product-range/prodigi-portfolio.pdf) (222 pages) | no date; portfolio created 5 Jun 2026 |
| Lulu [PDF creation settings](https://help.api.lulu.com/en/support/solutions/articles/64000254609-what-are-the-recommended-settings-for-the-interior-pdf-) | "modified 3 Oct 2024" |
| Lulu [Tips for formatting documents](https://help.lulu.com/en/support/solutions/articles/64000255583-tips-for-formatting-documents) | "updated 11 Jun 2026" |
| Lulu [Book Creation Guide](https://assets.lulu.com/media/guides/en/lulu-book-creation-guide.pdf) (PDF, InDesign 21.1) | no date in the file |
| Lulu [Getting Started guide](https://assets.lulu.com/media/guides/en/lulu-getting-started.pdf) (PDF) | file created 6 Feb 2026 |
| Lulu blog [book product types](https://blog.lulu.com/lulus-book-product-type-options/) | no date; footer 2026 |
| [WHCC photographic prints](https://www.whcc.com/products/photographic-prints/), [Mpix upload requirements](https://www.mpix.com/help/uploading-photos) | no date; footer 2026 |
| Bay Photo [accepted file formats](https://support.bayphoto.com/hc/en-us/articles/40335215683859-What-image-file-formats-are-accepted) | the page answers 403 to the fetch tool; read only as a search-result extract |
| [Library of Congress PDF/X family](https://www.loc.gov/preservation/digital/formats/fdd/fdd000124.shtml) | footer 5 Sep 2024, last significant update 8 May 2024 |
| Valvekens, [iText and PDF/X-4](https://mvalvekens.be/blog/2023/itext-pdfx.html) | 15 Jan 2023 |
| NPES, [Application Notes for PDF/X Standards, version 4](https://printtechnologies.org/standards/files/pdf-x-application-notes_v4-sep06.pdf) (PDF, read locally with pdftotext) | September 2006 |
| ICC [FOGRA39 registry entry](https://registry.color.org/cmyk-registry/fogra39), [Coated_Fogra39L_VIGC_300](https://registry.color.org/profile-registry/Coated_Fogra39L_VIGC_300) | created Dec 2006 |
| [ECI downloads](https://www.eci.org/en/downloads), [ECI offset colour standards](https://eci.org/doku.php_id=en_colorstandards_offset.html) | pages dated 2007 to 2022 inside |
| [colord](https://github.com/hughsie/colord) `data/profiles/FOGRA39L_coated.iccprofile.xml`; Debian `colord-data` 1.4.7-1build2 copyright file (on this host) | read 30 Nov 2026 |
| [notofonts/latin-greek-cyrillic releases](https://github.com/notofonts/latin-greek-cyrillic/releases) (`NotoSans-v2.015`, `NotoSerif-v2.015`) | both published 20 Nov 2024; newest of each |
| [CLDR 49](https://github.com/unicode-org/cldr/releases/tag/release-49) `common/supplemental/supplementalData.xml` | published 21 Oct 2026 |
| [Babel](https://babel.pocoo.org/en/latest/api/core.html) 2.19.0 | published 24 Nov 2026 |

## Question 1: the PDF stack

### Method

One program (`spike doc`) takes a render-document-like description and writes three 206 x 206 mm pages (200 mm
trim, 3 mm bleed): page 1 a full-bleed 2,433-pixel photo and a title; page 2 a white page with four captioned photos;
page 3 a title in Noto Serif, a wrapped paragraph in Noto Sans and a Noto Sans Bold heading, the texts holding
"Zöe Müller, Łódź, São Jorge, Ångström". Pages are krilla's; the lopdf pass adds what krilla lacks. `spike big` writes
N pages of one 4,000-pixel crop and a caption each. `rules.py` checks the eight rules of `INTERFACE.md` section 8,
and poppler, ExifTool and pypdfium2 read the result independently. Three runs of each timing.

### Results

| Question of the card | Answer, measured |
|---|---|
| Does krilla embed the JPEG bytes unchanged? | Yes. The SHA-256 of each image stream's raw bytes equals the crop file's, for 5 of 5 images (3 pages) and 300 of 300 (300 pages). `Image::from_jpeg` reads only the header (`jpeg_metadata` / `decode_jpeg` call `decode_headers`); the stream is written as `/DCTDecode`. A 4:4:4 quality-95 file, a progressive file and a file tagged by img-parts all passed unchanged too. |
| Does `no_device_cs` remove every device colour space? | Yes, with explicit RGB fills. With `no_device_cs = true` the file has 0 `DeviceRGB/Gray/CMYK` names and 0 `rg/RG/g/G/k/K` operators; with it off the same document has `/DeviceRGB` images and `rg`. krilla's default fill is `luma` black, which becomes an ICC grey: the program sets an RGB fill before every shape and text. |
| Which krilla output must the lopdf pass replace? | None, if `xmp_metadata = false`: then krilla writes no `/Metadata` and no `/OutputIntents`, and the lopdf pass only adds them. With `xmp_metadata = true` krilla writes an XMP packet with `xmpMM:RenditionClass = proof`, `pdf:PDFVersion`, no `pdfxid`, no `MetadataDate`, no `VersionID` (chunk_container.rs), which cannot be edited into X-4: leave it off. krilla's Info dictionary and trailer `ID` stay; the pass adds `GTS_PDFXVersion` and `Trapped` to Info. |
| PDF version, and can it be 1.6 or lower? | `ConfigurationBuilder::with_version(Pdf14|Pdf15|Pdf16|Pdf17|Pdf20)`: the header is `%PDF-1.4`, `1.6`, `1.7` as set. lopdf keeps the header on save. PDF/X-4 is "based on PDF 1.6" (LoC, Valvekens), so the program writes 1.6 for both `pdf_x4` and `pdf_plain`. |
| Time and peak memory, 300 pages of 3 MB images | 300 pages, 300 images, 816 MB of JPEG, a 854.8 MB file: wall 5.1, 5.8, 6.6 s (krilla 2.3 to 2.6 s, lopdf pass 1.3 to 1.8 s); peak resident 2.52 GB in all three runs. 100 pages (283 MB): 1.7 s, 0.84 GB. **Peak is 2.9 to 3.0 times the image bytes** (the images, krilla's copies in its chunks, the output buffer). At the interface's cap of 1.5 GiB of images that is about 4.4 GiB. |
| Which crate measures shaped width? | `rustybuzz =0.20.1` (MIT), the shaper krilla's `simple-text` feature already pulls; one copy in the lock (`cargo tree`). `rustybuzz::Face::from_slice`, `rustybuzz::shape(&face, &[], buffer)`, `glyph_positions()[i].x_advance * size / face.units_per_em()`. `Face` derefs to `ttf_parser::Face` 0.25.1, so `glyph_index(char)`, `ascender()` and `units_per_em()` come from there. No second font library is needed (`skrifa` 0.42.1 is also in the tree but unused). |
| Feature sets | krilla: `default = ["raster-images", "simple-text"]`, and `Image::from_jpeg` and `draw_text` both need them, so `default-features = false, features = ["simple-text", "raster-images"]` is identical to the defaults (the png, gif, image-webp, zune-jpeg and imagesize decoders come with `raster-images`; they only read headers here). lopdf: `default-features = false` builds (no `chrono`, no `rayon`); nothing else is needed. xmp-writer: no features (`pdfa` is off). img-parts: defaults. The tree is 131 crates; `cargo deny check licenses bans sources` with `engine/deny.toml` passes for all of them (the spike crate itself is "unlicensed", a workspace crate is not); duplicates warn only for `miniz_oxide` and `weezl`. |
| A character the font lacks | krilla draws `.notdef` with no fallback (its `simple_text` example says so). The cmap lookup `face.glyph_index(c).is_none()` before drawing works: the spike skipped "日本 not in Noto Sans", listed it in its report, and drew nothing. |
| Deterministic output? | Yes: three runs with fixed dates give the same SHA-256 for the final PDF and for krilla's raw PDF. Byte-stable golden tests are possible. |

### The eight rules on the spike file (`rules_3_pages.json`, `rules_300_pages.json`)

| Rule | Result |
|---|---|
| 1. qpdf check, not encrypted | `Pdf.check_pdf_syntax()` returned 0 problems on both files. **The method is not `Pdf.check`**: pikepdf 10.18.3 has no `check`; it has `check_pdf_syntax` (qpdf `--check`'s steps, in `_methods.py`). |
| 2. XMP and Info keys | XMP has `pdfxid:GTS_PDFXVersion = PDF/X-4`, `dc:title`, `xmp:CreateDate`, `ModifyDate`, `MetadataDate`, `xmpMM:DocumentID`, `InstanceID`, `VersionID = 1`, `RenditionClass = default`, `pdf:Trapped = False`. Info has `GTS_PDFXVersion (PDF/X-4)`, `Trapped /False`, `Title`, `CreationDate`, `ModDate`, equal to the XMP values; trailer `ID` present; header 1.6. poppler's `pdfinfo` reports "PDF subtype: PDF/X-4" (it reads the Info key: with that key removed it reports none, so keep it for older readers). |
| 3. One output intent | 1 intent, `/S /GTS_PDFX`, `OutputConditionIdentifier (FOGRA39)`, `RegistryName (http://www.color.org)`, `OutputCondition`, `Info`, embedded `DestOutputProfile` (class `prtr`, CMYK, `/N 4`). The key set is the one NPES shows for "characterization in the ICC registry, including device-independent colour" (Table 2 of the application notes). |
| 4. Boxes | every page: `TrimBox` inside `BleedBox` inside `MediaBox`; 8.5039 pt = 3 mm trim offset (krilla stores f32). |
| 5. Fonts and images | 3 of 3 fonts embedded (`CID TrueType`, subset); 5 of 5 images `/DCTDecode`, `ICCBased`, profile `sRGB` (krilla's own v2 profile, 736 bytes, one object shared by all images); 0 device colour. A crop that carries its own ICC profile makes krilla use that profile instead, so crops must carry none or the same sRGB profile. |
| 6. No transparency | 0 `SMask`, 0 `CA`/`ca` below 1, 0 page or form groups, 0 blend modes, 0 annotations, 0 JavaScript, 0 names tree, 0 optional content. krilla writes no transparency group on its pages. |
| 7. Pixels equal the crop file | 5 of 5 and 300 of 300 stream hashes equal; placed ppi read from the content stream: 299.99 (2,433 px over 206 mm), 184 to 208 for the COCO crops (a 640-pixel photo in a 78 mm slot), 508 for the 4,000-pixel crops. |
| 8. Text equals the layout texts | pypdfium2's text page returns the captions, the title, the wrapped paragraph and the heading in order, accented letters intact; the skipped CJK text is absent, as planned. |

The pages were rendered with pypdfium2 at 100 dpi and looked at: photos fill their slots, no stretching, captions sit
under the photos, the paragraph wraps inside its box, accents render. All eight rules therefore pass on the spike,
on both the 3-page and the 300-page file.

### What the stack cannot do, and its cost

- It cannot make the file "certified PDF/X-4" (no open validator exists; `INTERFACE.md` fact 5 stands). Nothing here
  needed printpdf's `ExternalXObject`, `pdf-writer` image dictionaries or any library outside the list.
- krilla holds every image in memory until `finish`; the lopdf pass loads the whole result once more. The peak is
  about 3 x the image bytes (above). Lowering the pass's share would mean an incremental update by hand: not worth it.
- `lopdf::Document::save_to` writes a classic cross-reference table; the file is valid, and a book of 100 pages gains
  123 KB for the profile and the XMP (the 3-page file: 1,897,050 to 2,020,761 bytes, of which 122,028 are the profile).

## Question 2: the profiles

Read 30 Nov 2026. Quotes are the pages' words. Every figure below is the page's, except where marked "ours".

### What the shops say

**Prodigi** (technical guide, 5 Dec 2025): PDF "PDF/X-4 profile (coated FOGRA 39)"; "Export in RGB. Prodigi converts to
CMYK using paper-specific profiles"; "Flatten all transparencies"; "Embed all fonts"; 300 dpi; "Match the book size
exactly"; "Do not add bleed or crop marks, the system generates both automatically"; safety margin 10 mm on all sides,
trimming varies by about 1 mm; hardcover and softcover "about 6 mm of content is hidden at the gutter"; layflat no
gutter loss; page count hardcover 24 to 300 (24 to 500 on 150 gsm gloss only), softcover 20 to 300, layflat 18 to 122,
even numbers only, odd counts are rejected; page 1 of the PDF is the front cover, page 2 the first content page "on the
right when opened", the last page the back cover; inside covers are blank and not in the PDF. Sizes the guide lists:
hardcover and softcover 9x9", 9x11", 11x9", 12x12", A4, A5; layflat 9x9", 12x12", A4 (A4 is 210 x 297 mm, landscape 297
x 210). **Prodigi's own pages disagree on sizes**: the product page (no date) lists A5 15x21 cm, A4 21x30 cm and square
21x21 cm; the set-up guide PDF (28 Sep 2026, the newest) lists A5 and A4 in portrait and landscape, 8.5x11" portrait,
11x8.5" landscape, 8.3x8.3" square and a second square (its dimensions column is an image I could not read); the
technical guide gives the inch list above. The three agree on A4, A5 and "no bleed, 10 mm". Prodigi's print file
requirements do not name a JPEG quality or chroma subsampling anywhere (the C-type page: "jpg or pdf", 300 dpi, an
ICC profile for matching).

**Lulu** (PDF creation settings, "modified 3 Oct 2024"; Book Creation Guide; Tips for formatting, "updated 11 Jun
2026"): one PDF of single pages with all interior content; bleed 0.125 in (3.175 mm); "Allow a 0.50 in Safety Margin
for all content"; gutter at least 0.2 in on the inner edge ("most books require 0.2 to 0.3 in"; the guide's table adds
0 in under 60 pages, 0.125 in at 61 to 150, 0.5 in at 151 to 400, 0.625 in at 400 to 600, 0.75 in over 600); 300 ppi,
"minimum 300 PPI, not exceeding 600 PPI" in the guide's specification list; "Lulu's printers use sRGB and CMYK ... sRGB
files can be converted"; the guide names the RGB profile "sRGB IEC61966-2.1" and the CMYK one "Coated GRACoL 2006"; **no
PDF/X requirement and no output intent** anywhere; fonts embedded or outlined; "flatten all transparent layers"; "do
NOT include trim or bleed marks"; no password protection; the first page is on the right (odd pages right); the cover
is a separate single-page spread PDF. Page counts: hardcover casewrap 24 to 800 (Getting Started guide, Feb 2026);
no step is stated for hardcover; the calculator shows the real limits per trim size. Photo trim sizes (guide table,
inches exact): Square 8.5 x 8.5 (216 mm, with bleed 8.75), US Letter Landscape 11 x 8.5 (279 x 216 mm), Small
Landscape 9 x 7 (229 x 178 mm), plus A4 210 x 297, A5 148 x 210, US Letter 8.5 x 11, Small Square 7.5 x 7.5 and 8
more. The Lulu blog names Letter Landscape and Square as its popular photo formats. The guide's "minimum 0.2 in/2.08
mm" is a typo for 5.08 mm.

### The four profiles (the content of `examples/print/profiles.json`; L-LO writes the file)

Fields of `PrintProfile` (`INTERFACE.md` section 12). Lengths in mm; `source_url` and `checked_on` are the cited page and
30 Nov 2026. "ours" means no shop sets it.

| | `office` | `shop_bleed` | `prodigi_book` | `lulu_interior` |
|---|---|---|---|---|
| kinds | book, calendar, prints, collage, contact_sheet | book, calendar, collage, contact_sheet | book | book |
| `standard` | `pdf_plain` | `pdf_x4` | `pdf_x4` | `pdf_plain` |
| output intent | none | FOGRA39 | FOGRA39 | none (Lulu asks for sRGB, no intent) |
| `bleed_mm` | 0 | 3 (guides of printers: 3 mm) | 0 (no bleed) | 3.175 |
| `safe_mm` | 6.35 (ours) | 5 (printers' guides: 3 to 5) | 10 | 12.7 |
| `gutter_mm` | 0 | 10 (inner side of books, a printers' guide) | 6 (hardcover and softcover) | 5.08 |
| `page_size_ids` | A4, Letter portrait and landscape | A4, A5, Letter, a square (ours; no shop sets them) | A5 P/L, A4 P/L, Letter P/L, square 210.8 (set-up guide); 228.6 square, 228.6 x 279.4, 279.4 x 228.6, 304.8 square (technical guide) | 215.9 square, 279.4 x 215.9, 228.6 x 177.8, 215.9 x 279.4, A4 P/L, A5, 190.5 square |
| `min_pages`, `max_pages`, `page_step` | 1, 1000, 1 (ours) | 4, 1000, 2 (ours) | 24, 300, 2 | 24, 800, 2 (Lulu states no step; ours) |
| `cover_pages` | none | none | `first_last` | none |
| `first_page_side` | any | any | `right` (the first content page, PDF page 2) | `right` |
| ppi asked | 300 (ours) | 300 | 300 | 300 to 600 |

`office` has no shop: its 6.35 mm (0.25 in) is the card's choice. The one HP page found (Deskjet 5150 and 6500 series,
`support.hp.com` document c00057333, read as a search extract) lists 6.4 mm left and right but 11.7 mm top and bottom on Letter, so an
old inkjet may still clip at top and bottom; the "fit to page" of the viewer covers that, and the app says so in the
export panel. `shop_bleed` is a generic profile: 3 mm bleed and 5 mm safe area are what the printers' guides read
(Multi-pages: 3 mm and 5 mm; Booksfactory: 3 mm and 5 mm; Docklands Media: all 8 printers giving a figure ask 3 mm); some
shops want 5 mm bleed, which is why the profile is data. Prodigi's gutter figure is "content hidden at the gutter"
(layflat has none); the layflat product is left out of `prodigi_book` (a different gutter and page range) and is
listed in open issues. `lulu_interior` takes the page minimum 5.08 mm gutter that Lulu's two pages state, not the
guide's table by page count (open issue 4).

### Print sizes, checked against labs' lists

`INTERFACE.md` section 6 rule 6 names 4x6, 5x7, 8x10, 11x14 in and 10x15, 13x18, 20x30 cm. Two labs' lists:

| Lab (page) | Sizes found |
|---|---|
| WHCC photographic prints | 4x6, 5x7, 8x10, 11x14 in all listed; 8x12, 12x18, 20x30 in too; "most products are printed at 300 DPI" |
| Mpix upload requirements | 4x6, 5x7, 8x10, 11x14 in listed with minimum and optimal pixel sizes; 8x12, 12x18, 20x30 in too |
| Prodigi C-types / portfolio | "3x3 to 30x40 in"; 4x6 = 102 x 152 mm ("sized to the nearest inch from US and AU, to the nearest cm elsewhere"); the portfolio lists 4x6" as 10 x 15 cm, 5x7" as 13 x 18 cm (and once 12 x 18) and 11x14" as 28 x 36 cm |

The four inch sizes are on both labs' lists. `10x15` and `13x18` cm are the metric names of 4x6 and 5x7 at Prodigi;
`20x30` cm has the aspect of the labs' 8x12 in (2:3). **Decision:** keep the seven sizes and add 8x12 in and 12x18 in
(both on both labs' lists; the same 2:3 aspect as 10x15 and 20x30 cm).

## Question 3: fonts and the output-intent profile

### Fonts

Noto Sans Regular and Bold and Noto Serif Regular, from `notofonts/latin-greek-cyrillic` release `NotoSans-v2.015`
and `NotoSerif-v2.015` (20 Nov 2024; the newest of both on 30 Nov 2026), the `unhinted/ttf` files:

| File | Bytes | Version | Glyphs mapped | SHA-256 |
|---|---|---|---|---|
| `NotoSans-Regular.ttf` | 431,364 | 2.015 | 2,965 | `f3961a9cde016d41a4879aecda1474d3a36d6bf54fa0e4643de029cc2248b0e8` |
| `NotoSans-Bold.ttf` | 432,376 | 2.015 | 2,965 | `87cb2d84472a7d66da659ee47b6cdb9552326e8c128245231f191b6ac72529d9` |
| `NotoSerif-Regular.ttf` | 482,540 | 2.015 | 2,965 | `a15cfbbc1539d707115111d672d590a3d70d4f74b4c0a315956da20ae19a14e1` |

Licence: SIL Open Font License 1.1 (name table entry 13; `OFL.txt` in the release, "Copyright 2022 The Noto Project
Authors"). Coverage checked with fontTools: every letter of "Zoë Müller Łódź São Paulo Ångström Þórðarson Čapek Ștefan
Nguyễn Đạt İstanbul ß ẞ", Greek and Cyrillic words, and ‘’“”–—…€№½° is mapped; no CJK, no Arabic, no emoji (the
`texts_unprintable` path of the interface covers those). The spike's PDF with these files passes all eight rules, shows
no difference in output size (2,020,761 bytes against 2,030,675 with the host's 2020 files) and embeds subsets only.
The host's Debian files (`fonts-noto-core` 20201225-2) are version 2.004 and 512 KB each: older and larger.

**Decision: vendor the three files** under `engine/crates/op_print/assets/fonts/` with `OFL.txt` (1.35 MB in all, byte-stable
output, no package in the image, version pinned by the checksums above). The OFL permits bundling and redistribution
with the licence; the fonts are not sold on their own. `ATTRIBUTION.md` line: "Noto Sans, Noto Serif (version
2.015), Copyright 2022 The Noto Project Authors, SIL Open Font License 1.1, https://github.com/notofonts/latin-greek-cyrillic".

### The output-intent profile

| Candidate | Size | Licence as read | Verdict |
|---|---|---|---|
| Adobe "Coated FOGRA39" (the file printpdf 0.13 bundles; `CoatedFOGRA39.icc` with `.LICENSE.txt`, "Adobe Color Profile Bundling Agreement") | 654,352 bytes | non-exclusive licence to distribute standalone, embedded in image files or bundled with application software, **on condition** that the distributor "defend, indemnify and hold harmless Adobe", obtains the end user's agreement under the Adobe EULA or its own licence with listed clauses, keeps Adobe's notices, and "may not modify". | **No.** The indemnity and the end-user licence flow-down are extra terms every redistributor of our image would have to pass on; they sit badly with an AGPL release (no legal reading was done; the other profiles need none of it). |
| ECI "ISO Coated v2 (ECI)" (`ISOcoated_v2_eci.icc`, based on FOGRA39L) | about 1.7 MB (not downloaded) | Heidelberg licence (Debian `icc-profiles` non-free copyright file): free distribution and use "on condition that ... always distributed together with this LICENSE", no charge for the profile, "not allowed to edit these PROFILES". ECI's own downloads page states no licence. | Fallback only: usable as a separate, unmodified file with its licence text, but it is not free software and downloads need the ECI licence in the image. |
| ICC registry `Coated_Fogra39L_VIGC_300.icc` | **8,652,444 bytes** | "made available by VIGC, with permission of X-rite ... may be used, embedded, exchanged, and shared without restriction. It may not be altered or sold without written permission of VIGC." | Licence acceptable but the profile is 8.6 MB: embedded in every PDF it would add 8.6 MB to each book. No. |
| colord `FOGRA39L_coated.icc` (colord 1.4.7, Debian `colord-data`, `/usr/share/color/icc/colord/`) | **122,028 bytes** | built by Little CMS from the FOGRA39L characterisation data (1,617 patches, "Fogra, www.fogra.org", December 2006) that the project's source XML carries; the XML says `<license>CC0</license>`; Debian lists `data/profiles/*` as CC0-1.0 and ships it in `main`; the profile's own copyright tag reads "This profile is free of known copyright restrictions". Profile class `prtr`, CMYK, version 2.2, description "FOGRA39L Coated". | **Yes, this one.** |

Is the 122 KB profile really FOGRA39? Thirteen CMYK patches (paper, the primaries, secondaries, a 300 percent mix, two
neutrals, 100 percent black) were converted to sRGB with the colord profile and with the 8.6 MB ICC-registry profile,
relative colorimetric, in ImageMagick 6.9.12: **largest difference 2 of 255 on any channel** (0 to 1 on 12 of 13
patches). Both are FOGRA39L.

**Decision: ship colord's `FOGRA39L_coated.icc`**, copied unchanged (SHA-256
`3ff7ca2a650ad47a8d2a929eb23ef162ccf979d013ade56e441c1f55156a261f`) into `engine/crates/op_print/assets/profiles/`, with a
`LICENSE.txt` naming CC0-1.0 and the source XML URL. Output intent strings: `OutputConditionIdentifier (FOGRA39)` (the
ICC registry's registered name for "FOGRA39", [registry entry](https://registry.color.org/cmyk-registry/fogra39)),
`RegistryName (http://www.color.org)`, `OutputCondition (Coated FOGRA39 (ISO 12647-2:2004))`, `Info (FOGRA39L Coated)`.
`ATTRIBUTION.md` line: "FOGRA39L Coated ICC profile, from the colord project (Richard Hughes), CC0-1.0, built from the
FOGRA39L characterisation data published by Fogra (www.fogra.org, December 2006)." One residual: Fogra's own terms for
that data were not found on any page (the ICC registry and ECI say only that it is free to download), so the CC0
claim rests on the colord project and on Debian's review; the fallback is ECI's profile and, after that, `pdf_plain`.

Print JPEGs (L-PE2) get an sRGB profile too. krilla already carries one: `sRGB-v2-magic.icc`, 736 bytes, from
Saucecontrol's Compact-ICC-Profiles, **CC0 1.0** (its `icc/README.md` and `LICENSE`). **Decision:** vendor that file as
`engine/crates/op_print/assets/profiles/sRGB-v2-magic.icc` (SHA-256 recorded in `artifacts_local/reports/lanes/RN12/`) with
the same CC0 note; krilla then embeds an identical profile object whether the crop is untagged or tagged by `tag-jpeg`.

### JPEG tagging spike (img-parts 0.4.2)

`Jpeg::from_bytes`, replace or insert the `APP0` JFIF segment (units 1, X and Y density 300), `set_icc_profile(Some(sRGB))`,
`encoder().bytes()`. On the 640 x 480 crop: ExifTool reads profile "sRGB", JFIF 1.01, 300 x 300 dpi, no EXIF, no GPS
tags; the entropy-coded scan bytes are identical to the input's, and the decoded pixel signature is identical. The
profile adds 754 bytes. The PDF pass accepts the tagged file (all eight rules green, one shared profile object).

## Question 4: defaults by country

`holidays` 0.109 (pinned, `pyproject.toml:92`) lists 251 two-letter country codes, not "a few". CLDR 49
(`supplementalData.xml`, SHA-256 `745150ec1408d50e1a272b65654a5dd645f3e60f5cc2898b576f725b28538d1a`, `weekData`
and `measurementData`) holds both facts in two small lists:

- `firstDay`: Sunday for 56 territories (AG AS BD BR BS BT BW BZ CA CO DM DO ET GT GU HK HN ID IL IN IS JM JP KE KH KR LA MH
  MM MO MT MX MZ NI NP PA PE PH PK PR PT PY SA SG SV TH TT TW UM US VE VI WS YE ZA ZW), Saturday for 14 (AF BH DJ DZ EG IQ
  IR JO KW LY OM QA SD SY), Friday for MV, Monday for every other territory (`001`); GB's Sunday entry is an
  `alt="variant"` (Shorter Oxford Dictionary) and is left out.
- `paperSize`: `US-Letter` for BZ CA CL CO CR GT MX NI PA PH PR SV US VE, `A4` for every other territory (`001`).

Babel 2.19.0 (BSD-3-Clause, 10.9 MB wheel, bundles CLDR 49, `Locale.parse("und_" + country).first_week_day`) was
tried against that table for all 251 codes: it agrees on 241; it answers Sunday for AO CV GW ST TL where the CLDR 49
file gives Monday, and raises `UnknownLocaleError` for AQ BQ BV HM TF. It has **no paper size** (its `global.dat` holds 16 tables, none for paper; no `paper` in `babel/*.py`). So Babel would be a new 11 MB dependency that answers half the question, differently from
the file it cites, and still needs the paper table.

**Decision: one cited table, no Babel.** `src/domain/print_defaults.py` (L-LO) holds two frozen sets and two functions:
`first_week_day(country: str | None) -> int` (Python's `calendar` numbering: 0 Monday, 4 Friday, 5 Saturday, 6 Sunday;
`None` or an unknown code gives Monday, the CLDR `001` default) and `default_paper(country: str | None) -> str`
(`"letter"` for the 14 codes above, `"a4"` otherwise). The module's docstring names CLDR 49, the file's path and the
SHA-256 above; its test checks all 56 + 14 + 1 + 14 codes and the defaults. No requirement line changes
(`requirements.txt`, `pyproject.toml`, `ATTRIBUTION.md` add nothing); CLDR data is under the Unicode licence
(https://www.unicode.org/copyright.html), whose notice goes in `ATTRIBUTION.md` as one line for the two lists.

## Findings

1. **The stack passes the eight rules** on a 3-page and a 300-page file with no library outside the interface's list.
   krilla embeds the JPEG bytes unchanged and writes no transparency group; `no_device_cs` removes every device
   colour space; `xmp_metadata = false` leaves nothing to replace; the lopdf pass adds the XMP, two Info keys and
   the output intent.
2. **`pikepdf.Pdf.check` does not exist in pikepdf 10.18.3**; the call is `check_pdf_syntax()`. `INTERFACE.md` section 8
   rule 1 and EK12 name the old call.
3. **Peak memory is about 3 x the image bytes**: 2.52 GB for 816 MB of images; 4.4 GiB at the interface's 1.5 GiB
   cap, more than a "1.5 GiB cap" suggests.
4. **The ladder floor of 1,200 px exceeds Lulu's 600 ppi maximum for small slots**: a slot of 2 in or less on its long
   side (a contact-sheet cell, a small grid cell) at 1,200 px is over 600 ppi and wastes bytes in every shop.
5. **Prodigi's three pages disagree on photo book sizes**, and Lulu publishes no page step and no per-size page limits.
6. **The Adobe profile cannot be shipped** (indemnity and end-user licence flow-down); the colord FOGRA39L profile
   (CC0, 122 KB) can, and matches the ICC registry's FOGRA39L profile within 2 of 255.
7. **Babel is not worth pinning**: no paper size, five answers that differ from CLDR 49, five territories it rejects.
8. **PDF/X-4 key list (review finding 7): the interface's list holds; the standard's text could not be read.** See below.

### Finding 7: the PDF/X-4 key list, against the best source available

ISO 15930-7:2010 is paywalled: the iteh.ai catalogue page fetched empty and iso.org answered 403. No free primary text
of the standard exists, so the list was re-checked against four sources and one independent implementation, and the
claim stays "identified and checked by rule":

- The Library of Congress format description, last significant update 8 May 2024: XMP is mandatory; "xmp:CreateDate,
  xmp:ModifyDate, xmp:MetadataDate, and dc:title" are required; "a UUID-based identifier for the document
  (xmpMM:DocumentID)" and a version identifier `xmpMM:VersionID` are required; the Info dictionary "is optional" and, if
  present, its values must match the XMP; `pdfxid:GTS_PDFXVersion` is mandatory in XMP; "PDF metadata must indicate
  whether the PDF has been trapped"; an output intent with an ICC profile must be present; the base is PDF 1.6;
  colour spaces must be device independent. It does not name `xmpMM:RenditionClass`, `xmpMM:InstanceID` or the key
  name for trapping.
- Valvekens (iText PDF/X-4 guide, 15 Jan 2023): lists `pdfxid:GTS_PDFXVersion = PDF/X-4`, `xmpMM:DocumentID`,
  `xmpMM:VersionID` and `xmpMM:RenditionClass` as mandatory, `xmp:CreateDate`, `ModifyDate`, `MetadataDate` as
  required, `pdf:Trapped` "must be set" (True or False), `dc:title` required; it cites no standard clause number.
- NPES application notes, version 4, September 2006: they cover PDF/X-1a, X-2 and X-3, not ISO 15930-7. They confirm
  that `Trapped` is a name object `/True` or `/False` (never a boolean, never Unknown), the output intent key sets
  (Table 2), and that tools should update `VersionID` when editing a file.
- The Prodigi set-up guide (28 Sep 2026) names ISO 15930-7 and PDF/X-4 as its recommended setting.
- poppler 24.02.0 recognised the spike's PDF as PDF/X-4 from the Info key.

**Result:** the ten XMP keys, the Info keys, the trailer ID and the output intent of `INTERFACE.md` section 8 rules 2
and 3 are what two independent readings of the standard require; `xmpMM:RenditionClass = default` (Valvekens) and
`xmpMM:InstanceID` (named by neither source; the interface lists it and krilla writes it) are kept although the Library of
Congress does not name them. Not confirmed from the standard itself:
whether a preflight may reject a `DocumentID` equal to the `InstanceID` (the spike's are equal, because krilla derives
both from the file hash; L-PE1 should write its own `DocumentID` from the document's `print_id` and an `InstanceID`
from the output's) and the exact `RenditionClass` wording; a shop's preflight is the final check, which the chapter
already keeps manual (owner question 1).

### O2: JPEG quality and chroma subsampling by the shops' pages

What the pages say about the JPEG itself, for prints (photo files uploaded to a lab):

| Page | JPEG requirement |
|---|---|
| WHCC | "tagged with an RGB Color Profile (P3, Adobe RGB, sRGB)"; "JPEG quality of 10 or higher in Photoshop, 90% in Lightroom"; 300 DPI; no subsampling rule |
| Mpix | "JPEG and PNG", "RGB files only"; minimum and optimal pixel sizes per print size; no quality, no subsampling, no profile rule on the page |
| Prodigi (C-type, wall art) | "jpg or pdf", 300 dpi, RGB; an ICC download for matching; no quality or subsampling rule |
| Bay Photo (search extract only) | JPG, sRGB or Adobe RGB embedded, 200 to 300 PPI, "Baseline Standard" encoding, 8 bits per channel |
| Lulu, Prodigi books | the PDF carries the images; no JPEG quality or subsampling rule on any page |

No shop asks for 4:4:4 or for a quality above 90. WHCC's bar (90 percent in Lightroom) equals the engine's default of
90; Bay Photo's "baseline" is what libjpeg-turbo writes (the engine's `crops.rs` header: baseline, 4:2:0, not
optimised). **Decision: keep quality 90 and 4:2:0 for prints and PDFs. No engine change, no per-cut quality.** Two shop
traits are covered by the tagging step, not the encoder: WHCC and Bay Photo want a tagged profile (the sRGB profile of
`tag-jpeg`), and Mpix's guidance on embedding could not be read (one secondary source says Mpix wants none): the
export panel states that the files carry sRGB. The spike checked that a 4:4:4 quality-95 crop and a progressive crop
pass through krilla unchanged, so a later switch costs only the engine setting `OP_FRAME_ENGINE_JPEG_QUALITY` (which is
global, and affects every crop).

## Open issues

1. **Page-size lists to confirm** (Prodigi): the three Prodigi documents disagree (above); `prodigi_book` lists the set-up
   guide's sizes first and the technical guide's second. Nothing is ordered by the app, so a wrong size costs a
   rejected upload, but the coordinator should pick one list before L-LO writes the file; the second "Square" row of
   the set-up guide could not be read.
2. **Memory cap.** At about 3 x image bytes the interface's 1.5 GiB of images is a 4.4 GiB child. Either lower the cap
   to 1 GiB (about 3 GiB; a 100-page, 250-photo book at 3 MB a photo is 750 MB) or give the hardened child a larger
   limit; `INTERFACE.md` section 7 and the chapter's 1.5 GiB figure change either way.
3. **Ladder floor.** Add 600 and 900 to the print ladder (still disjoint from the slideshow's 2,151) so small slots do
   not run over Lulu's 600 ppi and do not carry pixels nobody needs; `INTERFACE.md` fact 4 and L-LO change.
4. **Lulu gutter by page count.** One `gutter_mm` of 5.08 follows the two pages; the Book Creation Guide recommends
   more for 61 pages and up. A table in `PrintProfile` is a wire-model change (W12) the coordinator decides.
5. **Prodigi layflat** (18 to 122 pages, 210 x 210 and 297 x 297 mm, no gutter loss) is not in `prodigi_book`; it is a
   second profile if the owner wants it.
6. **Lulu page limits per trim size** are shown only in Lulu's calculator; the profile's 24 to 800 is the guide's general
   range for casewrap.
7. **Mpix and Bay Photo.** Bay Photo's page was read as a search extract; Mpix's embedding guidance was not read.
8. **README rows.** `docs/research/README.md` and the research table of `docs/design/README.md` need a row for this
   note; the card allows this file only, so the coordinator adds them.
9. **The 5 Jun 2026 and later shop pages** change without a date; `checked_on` in the profiles file is the guard.
10. **Newer releases noticed:** none for the four crates (pins are the latest on docs.rs on 30 Nov 2026); krilla 0.8.2 and
    lopdf 0.47.0 need Rust 1.92 and 1.88, below the workspace's 1.100.

## Reproduce

Nothing of the spike is in the tracked tree. Kept copies (gitignored): `artifacts_local/reports/lanes/RN12/`
(`spike/` = `Cargo.toml`, `Cargo.lock`, `src/main.rs`, `rules.py`, `genbig.sh`; `spike_book.pdf` and
`spike_book.krilla_raw.pdf`; `render/page1.png` to `page3.png` at 100 dpi; `rules_3_pages.json`,
`rules_300_pages.json`). To rebuild from a clean checkout:

```bash
# the spike (own target folder, low priority); the sources are in the folder above
mkdir -p .claude/tmp/rn12 && cp -r artifacts_local/reports/lanes/RN12/spike .claude/tmp/rn12/
cd .claude/tmp/rn12/spike && CARGO_TARGET_DIR=$SCRATCH/op-cargo/rn12 nice -n 19 cargo build --release
# crops: ImageMagick, engine settings, public photos
convert <photo>.jpg -gravity center -crop <w>x<h>+0+0 +repage -strip -colorspace sRGB -quality 90 -sampling-factor 4:2:0 <crop>.jpg
# the PDF (fonts: the three Noto files above; icc: colord's FOGRA39L_coated.icc)
$CARGO_TARGET_DIR/release/spike doc <crops> out.pdf <FOGRA39L_coated.icc> <fonts> ; $CARGO_TARGET_DIR/release/spike tag in.jpg out.jpg <sRGB-v2-magic.icc>
# the rules (a throwaway venv with pikepdf, pypdfium2, lxml)
python3 -m venv v && v/bin/pip install pikepdf pypdfium2 lxml && v/bin/python -I rules.py out.pdf <crops>
# the 300-page load: genbig.sh <dir> 300, then /usr/bin/time -v $CARGO_TARGET_DIR/release/spike big <dir> out.pdf <icc> <fonts> 300
# the licence and size checks: cargo tree -d; cargo deny --config engine/deny.toml check licenses bans sources
# the profile match: convert xc:"cmyk(...%)" -colorspace CMYK -profile A.icc -intent relative -profile sRGB.icc ...
```

## Decision

Read by L-PE1, L-PE2, L-LO. Everything below follows from the results above.

**Crates (exact pins in `[workspace.dependencies]`, L-PE1 adds all four):** `krilla = { version = "=0.8.2",
default-features = false, features = ["simple-text", "raster-images"] }` (the same as its defaults, both are needed);
`lopdf = { version = "=0.47.0", default-features = false }`; `xmp-writer = "=0.3.3"`; `img-parts = "=0.4.2"`; the
shaper `rustybuzz = "=0.20.1"` (krilla's own version; one copy in the lock). No other library, no alternative needed.

**krilla settings:** `Configuration` with `PdfVersion::Pdf16`; `SerializeSettings { no_device_cs: true, xmp_metadata:
false, compress_content_streams: true }`; `Metadata` with title, creator, producer and creation date from the render
document's `created`; an explicit RGB `Fill` before every shape and text; trim and bleed boxes by
`PageSettings::with_trim_box` and `with_bleed_box` (krilla converts from the top-left).

**lopdf pass (`pdf_x4` only):** `Document::load_mem`; one XMP stream from `xmp-writer` (`title`, `creator_tool`, `producer`,
`create_date`, `modify_date`, `metadata_date`, `format`, `document_id`, `instance_id`, `version_id("1")`,
`rendition_class(Default)`, `pdfx_version("PDF/X-4")`, `trapped(false)`) as the catalog's `/Metadata`; an
`/OutputIntents` array with one dictionary (`Type`, `S /GTS_PDFX`, `OutputConditionIdentifier (FOGRA39)`, `OutputCondition`,
`RegistryName (http://www.color.org)`, `Info`, `DestOutputProfile` = a stream with `/N 4`); Info `GTS_PDFXVersion (PDF/X-4)`
and `Trapped /False`; `save_to`. For `pdf_plain` krilla's output is written as it is (it has an Info dictionary, a trailer
ID, ICC-based sRGB colour and no output intent). `DocumentID` from the document's `print_id`, `InstanceID` from the
output (finding 7).

**Text:** measured with rustybuzz's `shape` advances over `units_per_em`; the cmap test is `Face::glyph_index`; the glyph
check runs before drawing and fills `texts_unprintable`.

**Fonts:** `engine/crates/op_print/assets/fonts/NotoSans-Regular.ttf`, `NotoSans-Bold.ttf`, `NotoSerif-Regular.ttf` (version 2.015,
unhinted, SHA-256 above) and `OFL.txt`; SIL OFL 1.1.

**Profiles:** `engine/crates/op_print/assets/profiles/FOGRA39L_coated.icc` (colord 1.4.7, CC0-1.0, 122,028 bytes, SHA-256
above) and `sRGB-v2-magic.icc` (CC0-1.0, 736 bytes), each with a licence file. `ATTRIBUTION.md` lines: krilla, lopdf,
xmp-writer, img-parts and rustybuzz (MIT or MIT/Apache-2.0); Noto Sans and Noto Serif 2.015 (SIL OFL 1.1, Copyright 2022
The Noto Project Authors); "FOGRA39L Coated ICC profile, colord project (Richard Hughes), CC0-1.0, built from the FOGRA39L
characterisation data published by Fogra (www.fogra.org, December 2006)"; "sRGB v2 compact ICC profile,
saucecontrol/Compact-ICC-Profiles, CC0 1.0"; CLDR 49 data under the Unicode licence. If the FOGRA39L profile is ever
refused: ECI "ISO Coated v2 (ECI)" with the Heidelberg licence text, else `pdf_plain` for every profile.

**Profiles table:** as in Question 2 (`office`, `shop_bleed`, `prodigi_book`, `lulu_interior`), with `standard` `pdf_plain`,
`pdf_x4`, `pdf_x4`, `pdf_plain` in that order. Print sizes: the seven of `INTERFACE.md` plus 8x12 in and 12x18 in.
The default JPEG quality stays 90 with 4:2:0 for every shop.

**Country defaults:** one cited CLDR 49 table in `src/domain/print_defaults.py` (no Babel; no change to
`requirements.txt`, `pyproject.toml`), with the two functions above.

**Changes to `INTERFACE.md` (the coordinator writes the change note before stage 1):**
1. Section 8 rule 1 and EK12: `pikepdf.Pdf.check_pdf_syntax()`, not `Pdf.check`.
2. Section 7, libraries: krilla's feature line (`simple-text` and `raster-images`, the defaults) and `xmp_metadata: false`;
   section 8 rule 3 also names `RegistryName`, `OutputCondition` and `Info` in the output intent; `DocumentID` and
   `InstanceID` are written by L-PE1.
3. Section 7, limits: the 1.5 GiB image limit becomes 1 GiB, or the child's memory limit is set to 4.5 GiB (open issue 2).
4. Fact 4, the print ladder: add 600 and 900 (open issue 3).
5. Section 6 rule 6: add 8x12 in and 12x18 in to the print sizes.
6. Section 7, "Output intent profile": FOGRA39L from colord (CC0), identifier `FOGRA39`; Lulu and the office profile are
   `pdf_plain` (no output intent); the sRGB profile for `tag-jpeg` is `sRGB-v2-magic.icc`.
7. Section 6 rule 5 and section 13: week start and paper by the CLDR table (no Babel).
