# OpenProcessor

**Turn an existing detector into your own model.**
OpenProcessor finds the objects, you name them in your own classes cluster by cluster, and it trains and serves
the model you need, on your own GPU. It is also a self-hosted photo library.

![Public COCO photos with the boxes and class names that POST /detect returned for them](docs-site/static/img/hero/hero.gif)

**[Documentation](https://davidamacey.github.io/OpenProcessor/)** ·
[Choose your path](docs-site/docs/getting-started/choose-your-path.mdx) ·
[Quick start](docs-site/docs/getting-started/quick-start.mdx)

## What it does for you

- **"My detector says car. I need the make and model."** Similar objects are grouped together, so one decision
  names a whole group. Create classes by name, move the outliers out and fix boxes as you go.
- **"I don't want to start from a blank page."** Your detector's answers arrive as machine labels, you can import
  YOLO or COCO datasets, and a vision-language model can suggest labels if you turn one on. A label a person set
  is never overwritten by a machine.
- **"I need a model I can run."** Export the dataset, train YOLO26, compare it on held-out photos and promote it.
  Call `/detect?model_name=<project>__<name>` (in the `default` project, just `<name>`) and it answers in your
  classes. You can also add a YOLO detector you already have (`.pt` or `.onnx`).
- **"I want my photos on my own machine."** A timeline, albums, people, places, memories, search by meaning,
  video, sharing, accounts and backup, on the same engine.

The web app is **Cropwright**. Every route also works from `curl` or a client generated from the
[OpenAPI contracts](contracts/README.md).

## A look

![The Workspace Clusters view: cluster cards of similar objects beside the class list](docs-site/static/img/screenshots/app/workspace-clusters-1440.webp)

Cluster review: name a whole group of similar objects at once.

![The Photos timeline of a library, grouped by month](docs-site/static/img/screenshots/app/library-photos-1440.webp)

The photo library: your years of photos on one timeline.

![The Train page, with the training cohorts per class](docs-site/static/img/screenshots/app/workspace-train-1440.webp)

Training: train on your exported set, then compare and promote the winner.

<img src="docs-site/static/img/screenshots/app/library-photos-430.webp" alt="The Photos timeline on a phone" width="320">

The same library in a phone browser.

## Quick start

You need Linux, Docker with Compose v2, an NVIDIA GPU with driver R580 or newer and the NVIDIA Container
Toolkit. Details: [prerequisites](INSTALLATION.md#prerequisites) and
[GPU sizing](docs-site/docs/deployment/gpu-sizing.mdx).

```bash
curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenProcessor/main/setup-openprocessor.sh | bash
```

This installs the latest release into `./openprocessor/`, with no git clone: images are downloaded ready-made, and
only the optional video tier builds one on your machine. It asks what to install, downloads the models, starts
everything, runs a health check and prints a one-time link to set up the first account.

### Tiers

`--tiers` picks what is installed: `core` (the inference API), `curation`, `segmenter`, `vlm`, `trainer`,
`cropwright` (the web app), `render` and `video` (builds its engine on your machine, about a 10 GB download, after
you accept NVIDIA's DeepStream license). For the photo library alone use `--tiers core,cropwright,render`; the
project tiers can be added later without importing your photos again. Sizes and flags:
[installer walkthrough](docs-site/docs/getting-started/installer.mdx).

Your other apps can use the same image engine: they sign in and get boxes, faces, text and vectors for the pictures
they send, and `--tiers engine` installs the engine alone, `--tiers engine,segmenter` with AI masks (SAM 3). See
[Use the engine from another app](docs-site/docs/guides/use-the-engine-from-another-app.mdx).

### Open Cropwright

Open the setup link the installer printed (`./openprocessor user setup-link` in the install folder makes a new
one). Cropwright is on port 5184: `https://<this computer's address>:5184` from your network, or
`http://localhost:5184` after a `--local-only` install. Your browser warns about the certificate until you
[trust it once](INSTALLATION.md#use-it-from-other-computers-on-your-network). Without the web app, see
[sign-in](INSTALLATION.md#sign-in-https-and-single-sign-on).

Cropwright is reachable on your LAN by default, for homelab or
small-business use. The API itself stays bound to 127.0.0.1. Signed-in people reach it through Cropwright. On a LAN bind,
people sign in to Cropwright with their own accounts (an administrator adds them). Pass
`--local-only` to opt out and keep everything on 127.0.0.1. Never port-forward
any OpenProcessor port to the public internet; use a reverse proxy with
authentication if you need remote access. This is not hardening for the open internet:
read [SECURITY.md](SECURITY.md).

### Your first `/detect` call

In Cropwright, under **Account, API keys**, make a key with the **Use the models** permission. Then:

```bash
export OP_API_KEY=op_...   # your key
curl -X POST http://127.0.0.1:4603/detect \
  -H "Authorization: Bearer $OP_API_KEY" -F "image=@your-image.jpg"
```

The answer lists each object with its class name, confidence and box, in coordinates from 0.0 to 1.0.
`http://127.0.0.1:4603/ready` says whether the stack is up and needs no key.

### Verify the download yourself

```bash
V=vX.Y.Z   # the release you want
curl -fsSLO https://github.com/davidamacey/OpenProcessor/releases/download/$V/setup-openprocessor.sh
curl -fsSLO https://github.com/davidamacey/OpenProcessor/releases/download/$V/SHA256SUMS
grep ' setup-openprocessor.sh$' SHA256SUMS | sha256sum -c -
bash setup-openprocessor.sh --version "$V"
```

`SHA256SUMS` comes from the same place as the files it covers. It proves **integrity**, **not authenticity**.

### Upgrade, or build from source

- From 0.7.0: run `./openprocessor upgrade` after you read the
  [upgrade notes](docs/releases/upgrade_0.7.0_to_0.8.0.md). An install of 0.6.x cannot be upgraded in place.
- From source: `git clone https://github.com/davidamacey/OpenProcessor.git && cd OpenProcessor && ./scripts/setup.sh`
  ([guide](INSTALLATION.md#install-from-source)).

### Example: cars and wheels

A public, end-to-end example: find cars, find the wheels on each, train a wheel detector and call it.
[Wheel example](docs-site/docs/guides/wheel-example.mdx).

## API endpoints

All on port 4603. Parameters and answers: [core routes](docs-site/docs/api-reference/core.mdx).

A key with **Use the models** opens only `/detect`, `/embed`, `/ocr`, `/analyze`, `/faces/detect`,
`/faces/recognize` and `/faces/verify`. Search, ingest, people and query routes use the install owner's built-in
library and, like `/models/` and projects, need **Read workspaces** or **Change workspaces**. The photo libraries
under `/curation/` need **Read libraries** or **Change libraries**.

| For | Routes |
|---|---|
| Objects, text, everything at once | `/detect`, `/detect/batch`, `/ocr/predict`, `/ocr/batch`, `/analyze`, `/analyze/batch` |
| Faces and people | `/faces/detect`, `/faces/recognize`, `/faces/verify`, `/faces/search`, `/faces/identify`, `/persons` |
| Embeddings and search | `/embed/image`, `/embed/text`, `/embed/batch`, `/embed/boxes`, `/search/image`, `/search/text`, `/search/face`, `/search/ocr`, `/search/object` |
| Your library | `/ingest`, `/ingest/batch`, `/ingest/directory`, `/query/image/{image_id}`, `/query/stats`, `/query/duplicates` |
| Models and health | `/models/`, `/ready` |
| Projects and labeling | `/curation/...` ([contract](docs/design/curation_api_contract.md)) |

## Speed, honestly

<!-- speed-table:start -->
Preliminary, one host. The speed run for this release has not been made yet, so there are no numbers here.

| Executor | Photos per second | Time per stage |
|---|---|---|
| `auto` (TensorRT engines where they are built) | not measured yet | not measured yet |
| `rust` (the engine's own GPU kernels) | not measured yet | not measured yet |

Card, date and photo set: not measured yet.
<!-- speed-table:end -->

Measurement history: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Links

- Use it: [docs site](https://davidamacey.github.io/OpenProcessor/),
  [curation workflow](docs-site/docs/operations/curation-workflow.mdx),
  [Cropwright guide](docs-site/docs/cropwright/getting-started/introduction.md),
  [INSTALLATION.md](INSTALLATION.md)
- Understand it: [vision and goals](docs/VISION_AND_GOALS.md), [architecture](docs/ARCHITECTURE.md),
  [curation](docs/CURATION.md), [design and plans](docs/design/README.md)
- Change it: [CONTRIBUTING.md](CONTRIBUTING.md), [CLAUDE.md](CLAUDE.md), [model export](export/README.md)
- Releases: [CHANGELOG.md](CHANGELOG.md), [0.8.0 release notes](docs/releases/v0.8.0.md)

## License

[AGPL-3.0-or-later](LICENSE). Models and third-party components keep their own licenses:
[ATTRIBUTION.md](ATTRIBUTION.md).
