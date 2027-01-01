# Installation Guide

Two ways to install OpenProcessor:

- **The one-line installer** (`setup-openprocessor.sh`): a pinned release into
  its own directory, no git clone, no image build, no host Python. Use this to
  run OpenProcessor.
- **From source** (`git clone` + `scripts/setup.sh`): for development or to
  build the images yourself. See [Install from source](#install-from-source).

---

## One-line installer

```bash
curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenProcessor/main/setup-openprocessor.sh | bash
```

What it does, in order:

1. Resolves the release (latest, or `--version vX.Y.Z`), downloads that
   release's `setup-openprocessor.sh` and `SHA256SUMS`, checks the checksum and
   runs the verified copy. A truncated download is a syntax error before
   anything runs.
2. Downloads the release bundle and checks every file against `SHA256SUMS`.
3. Checks Docker, Compose, the GPUs and free disk; asks which tiers you want
   (or takes `--tiers`), and plans GPU placement; it prints the plan (the placement,
   one `MEM` line per placed service and an `OFF` line naming what is left out; see
   [Library, projects, or both](#library-projects-or-both)). An install recorded as
   0.6.x or older is refused with "this version cannot upgrade in place; export your
   datasets and import them" before anything is changed. The disk check counts the
   images against Docker's data root and the models, data and caches (20 GB)
   against the install directory's filesystem; when both are one filesystem
   the two add up. On an upgrade the check runs first, before the backup and
   before any file is replaced, so a refused upgrade leaves the install as it
   was; it credits what the install already holds (models, data, caches) and asks
   only for the growth, never less than 20 GB. `--force` goes on anyway.
4. Writes `.env` (mode 600): tiers as `COMPOSE_PROFILES`, ports, image digests
   from `images.lock`, the GPU plan and the API worker count. It never changes
   a value you set yourself.
5. Pulls the images and checks each one's digest against `images.lock`.
6. Fetches the verified model files, starts everything and
   runs a health check, then makes the service API keys (`user service-keys`
   below; the workers it changes restart), then loads the GeoNames place names (see
   `places install` below; a host without network access only gets a warning).
7. Prints a summary: URLs, the security
   note and the management commands.

State lives in `<dir>/.install/` (`state.json`, `install.log`, mode 600).

Each installer run writes where its time went to `.install/timings-<utc>.tsv` (step, start, seconds, result)
and prints the same table, slowest first, in its summary.

### Prerequisites

- Linux with Docker Engine and Docker Compose v2.
- An NVIDIA GPU (compute capability 7.5 or newer) and driver R580 or newer (the images are
  CUDA 13.5; CUDA 13.x runs on drivers >= 580,
  [CUDA Toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)),
  with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  The installer never installs packages or changes the Docker daemon config;
  it tells you what is missing and stops.
- Disk for the tiers you pick, on both the install dir and Docker's data root
  (tier sizes: [installer tiers](docs-site/docs/getting-started/installer.mdx#tiers)), plus 20 GB headroom.
- Solid-state storage for the PostgreSQL and Valkey data. Docker's data root is often a
  spinning array, where every database commit waits on the disk and ingest is several times slower.
  Pass `--data-dir /path/on/ssd` to the installer (or set `OP_DATA_DIR=/path/on/ssd` in `.env`); the installer and `./openprocessor status` warn about a
  rotating disk. Moving existing data:
  [Storage and sizing](docs-site/docs/operations/storage.mdx#moving-existing-databases).
- For the `segmenter` tier: a HuggingFace token with access to SAM 3 (gated).
  Pass it with `HF_TOKEN_FILE=<path>` (or `HF_TOKEN`), or paste it at the prompt; it is kept in `secrets/huggingface/token`.
  An unattended install (`--unattended`, or no terminal) without a token does not
  fail: it drops the segmenter from the recommended tiers and logs a warning, and
  an explicit `--tiers ...,segmenter` then stops at the missing token. For
  scripted installs always set `HF_TOKEN_FILE` (a file with mode 600) and name the tier.

Hardware (the same table as [Deployment and GPU sizing](docs-site/docs/deployment/gpu-sizing.mdx#hardware),
which also has the profile table):

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA, 8 GB+ VRAM, Ampere or newer | A100 / A6000 / RTX 4090 class, 16 GB+ |
| RAM | 16 GB | 64 GB |
| CPU | 16 cores | 48+ cores |
| Storage | SSD for the database, search and queue data (`OP_DATA_DIR`) | NVMe SSD for image storage and the data |

<details>
<summary>Installing the NVIDIA Container Toolkit (Ubuntu/Debian)</summary>

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify the toolkit is configured
docker info | grep -i nvidia
nvidia-smi
```

</details>

### Verifying the download

See [README: Verify the download yourself](README.md#verify-the-download-yourself).
`SHA256SUMS` and `images.lock` are **integrity** checks: they
catch a truncated or corrupted download and a release whose files disagree
with each other. They come from the same origin as the files they cover, so
they do not prove **authenticity**. Signing is follow-up work.

### Library, projects, or both

OpenProcessor has two sides. The **photo library** (the gallery, timeline, people, places, memories, search)
is what many people want on its own, like a self-hosted photo app. The **projects** side is for labeling
your own classes and training a model; it adds a vision-language model (VLM), the segmenter and the trainer.
You pick one at install time and can widen it later.

| You want | `--tiers` | Left off |
|---|---|---|
| The photo library only | `core,cropwright,render` (`render` is only for slideshow videos) | `curation`, `segmenter`, `vlm`, `trainer` |
| Library and projects | `core,curation,vlm,trainer,cropwright,render` (add `segmenter` for text-prompted regions) | nothing |

```bash
# the library alone
./setup-openprocessor.sh --tiers core,cropwright,render
# later: turn the project tiers on, same install folder, same photos
./setup-openprocessor.sh --tiers core,curation,vlm,trainer,cropwright,render
```

Nothing is ingested again when you widen: the second run starts only the new containers and loads only the
new models, and the photos, faces, places and memories you already have stay. `cropwright` and `render` need
`core` only; `curation` needs `core`; `vlm`, `trainer` and `segmenter` need `core` and `curation`
(`segmenter` also goes with [`engine`](#the-image-engine-alone)). Add
`--dry-run` to either command to see the plan first.

**What the plan says.** Before it starts anything the installer prints the GPU plan. Each `MEM` line is the
planned card memory of one service (the models the frame engine serves, the PE encoders, the MobileCLIP2-S2 encoders, the frame
engine, and the VLM only when its tier is on); these are planned figures, not measured peaks. The `ENC` line
names the library encoder and its license. The `OFF` line names what the plan leaves out and why, for example
`OFF  curation (tier off), segmenter (tier off), vlm (tier off), trainer (tier off)`.
The profile follows the free memory of the frame engine's card (`full` at 40 GB or more free, `standard` at 16 GB,
`small` at 11 GiB (11,264 MiB), else `minimal`; [GPU sizing](docs-site/docs/deployment/gpu-sizing.mdx)). A card under
11 GiB free gets `minimal`: the detector, the face models and OCR, with the library encoder you choose
(below). OCR is installed on every profile. PE-Core is installed with the `curation` tier or when it is the
library encoder; plate text needs the `curation` tier.

**Weights, then engines.** The installer fetches the model files (`model.safetensors` and `model.json` per model, hash-verified) into `models/`, then builds a TensorRT engine for each model the settings run on TensorRT (the `engines` group, last, in the export image on the frame engine's card; `models/<name>/<version>/trt/<key>/`). `--executor auto` (the default) runs an engine where a current one exists and the `rust` executor otherwise, saying why in the engine's log and its `op_frame_engine_model_executor` metric; `--executor rust` skips the build and never uses TensorRT; `--executor tensorrt` refuses a model with no current engine. The build is bound to this card, this TensorRT version and these weights, so a new card, a new engine image or new weights make the engines stale: `./openprocessor models engines` (or `models repair`) rebuilds them, and `update` and `upgrade` check them. The build runs once per engine, takes minutes per model, and needs the GPU the frame engine uses. `./openprocessor models install` and `models repair` fetch or re-fetch the weights; the frame engine loads weights and engines at start.

**NVIDIA's license.** The frame engine's image carries NVIDIA's TensorRT runtime (`libnvinfer`, `libnvinfer_plugin`), and the export image carries its builder. They stay under NVIDIA's own terms (the TensorRT SLA, at `/usr/share/doc/tensorrt/LICENSE.txt` in the image); the AGPL covers this project's files only. `--executor rust` installs the same images but never loads or builds with TensorRT.

**Encoders.** A library searches, groups and finds near-duplicates with one encoder. `OP_CORE_ENCODER` in
`.env` is the encoder of the built-in `core` library and the default of every library; each library can
choose the other one when it is built (Cropwright Settings, Library, Search model, or
`PUT /curation/projects/{project}/library/encoder`), which re-embeds that library with no restart.
Workspaces (curation projects) are always PE.
`--encoder pe` is PE-Core L/14-336 (Apache-2.0 weights, needs about 2 GB more card memory than MobileCLIP2-S2).
`--encoder mobileclip` is MobileCLIP2-S2, the small encoder for a card that cannot hold PE; its weights are
Apple's research license (`apple-amlr`, [ATTRIBUTION.md](ATTRIBUTION.md)), so the option is your acceptance
of that license and the installer never picks it silently. `--encoder both` builds both engine sets (the
license applies) so a later switch is a re-embed with no install. `--serve pe|mobileclip` chooses which one
serves (`./setup-openprocessor.sh --encoder both --serve mobileclip`); without it PE serves unless
`OP_CORE_ENCODER=mobileclip` is in the environment or `.env`. `--serve` with `--encoder pe` or `mobileclip` must
name that same encoder, else the installer stops with exit 2. With no `--encoder`, PE is used where it fits
the frame engine's card next to the profile's models; where it does not, an unattended run stops with exit 9 and the
words of the license (`--yes` is not consent) and an interactive run asks you to type `accept`.
`--encoder pe` on a card where PE does not fit is refused. A re-run keeps the encoder in `.env`. Changing it
(`--encoder` with the other value) means each library needs a re-embed (`POST
/curation/projects/{project}/library/encoder/re_embed`), not a re-ingest; the models of the first encoder
stay exported and load on demand, so the old vectors can be read until the re-embed is done, and
`./openprocessor models install` fetches the model sets the install recorded.

**Without the project tiers.** The library works fully. Creating a workspace is refused with HTTP 409
`project_tiers_off` and one sentence in the dialog: "This install has the photo library only. Workspaces for
labeling and training need the tiers curation, vlm, trainer: run the installer again with --tiers ...",
followed by the exact list to pass for your install.

**One folder for the model files.** The downloaded model files (the Hugging Face hub cache, the vLLM cache and
the source weights) are large and the same for every install. Name one folder once with
`--model-cache DIR` (or `OP_MODEL_CACHE_DIR` in `.env`) and every install that names the same folder shares
one copy: the hub cache goes to `DIR/huggingface`, the vLLM cache to `DIR/vllm` and the weights to
`DIR/pytorch_models`. The engine builds keep their work there too: `DIR/tensorrt_timing` (TensorRT timing
caches), `DIR/prepared` (the prepared ONNX graphs and their FP16 copies) and `DIR/engines` (the built engines, which a
later repair or reinstall on the same card and toolchain checks and reuses instead of building). Nothing prunes
`DIR/prepared` or `DIR/engines`: delete them while no engine build is running to get the disk back. With no setting `DIR` is `./cache`, so the weights are in `./cache/pytorch_models`; an upgrade from 0.7.0 moves the old `./pytorch_models` there once. The folder may be on a NAS; it must be writable by the user who runs the installer.
What stays beside each install: the model files (`./models`, one `model.safetensors` and `model.json` per model, with the engines the install serves) and the data (`./data`). Every downloaded model has a pinned revision (a
commit, never a branch; the VLM catalog column is `revision`), so two installs get the same bytes. When
every pinned model is already in the cache, `--offline-models` (`HF_HUB_OFFLINE=1`) starts the stack with no
call to the Hugging Face hub.

**A read-only model store.** Several installs on one host can also read the downloaded files from one folder that
none of them writes: `--model-store DIR` (or `OP_MODEL_STORE_DIR` in `.env`), an absolute path outside the install
folder and the model cache. `DIR` holds `pytorch_models/`, `huggingface/`, `vllm/` and `sam3/`, the four folders of
a model cache that hold downloads, so a cache that an install has filled can serve as a store. The hub cache, the vLLM
cache and the SAM 3 files are mounted from the store read-only, the export services read its publisher files and a
supplied plate detector, and the Hugging Face libraries run offline. What an install builds (`engines/`, `prepared/`,
`tensorrt_timing/`) and the weights you upload to it stay in the model cache. Install, upgrade and uninstall create,
change and remove nothing in the store. A missing folder stops the installation and the start, and a model file the
store lacks is refused, never downloaded, so fill the store first.

### The image engine alone

`--tiers engine` installs the frame engine and nothing of the product: no database, no accounts, no web page.
Other apps send it pictures and get back boxes, faces, text and vectors
([use the engine from another app](docs-site/docs/guides/use-the-engine-from-another-app.mdx)).

```bash
./setup-openprocessor.sh --tiers engine
./openprocessor engine-clients add my-app
```

- `engine` is chosen alone or with `segmenter` ([below](#ai-masks-for-your-other-apps)): `--tiers engine,core` is
  refused, and `--all` does not include it. Options that belong
  to the product (`--with-monitoring`, `--sample-data`, `--storage`, `--layout home`, `--data-dir`,
  `--backup-dir`, `--vlm-remote`, the OpenTranscribe options) are refused too.
- It runs `frame-engine` and the one-shot `volumes-init`. It is on the compose networks `op_net` and
  `engine_net`, and publishes its metrics on this computer (port 4613). Nothing else is published until you run `engine-clients publish`.
- It makes `secrets/engine/`, an empty `secrets/tls/` and an empty Hugging Face token file, and no database,
  queue or account secret.
- The model groups are `preflight`, `yolo`, `faces`, `ocr`, `pose`, the encoder you chose and `engines`. The
  install still downloads the API and export images, which its one-shot steps use.
- On such an install the commands are `start`, `stop`, `restart`, `status`, `health`, `logs`, `models`,
  `download`, `engine-clients`, `upgrade`, `repair` and `uninstall`; the product's commands say that they are part of the product.
- You can turn the product on later: run the installer again with the product tiers in the same folder. A product
  install cannot be narrowed to `engine`; install the engine in its own folder (`--dir`, `--project`).

A product install has the same engine. You add clients to it the same way; nothing else changes.

#### AI masks for your other apps

`--tiers engine,segmenter` adds the segmenter, which runs SAM 3, so the engine's `SegmentPrompt` method answers
masks from clicks and words
([click to mask](docs-site/docs/guides/use-the-engine-from-another-app.mdx#click-to-mask)).

```bash
./setup-openprocessor.sh --tiers engine,segmenter
```

- SAM 3 is gated: give a HuggingFace token as for the segmenter tier ([Prerequisites](#prerequisites)). The installer shows the SAM
  License and records that it did, in `.install/sam3_licence_shown`. The license also covers what the apps that
  call your engine do with the masks.
- It also runs the `segmenter` service. No port of it is published: the engine asks it over the compose network,
  and it has no sign-in of its own.
- The segmenter loads its model when somebody asks for a mask and gives the card memory back after 5 minutes
  without work (`SEGMENTER_LOAD=on_demand`, `SEGMENTER_IDLE_UNLOAD_S=300`). The first call after that can answer
  `MODEL_LOADING`: send it again.
- `start`, `restart segmenter`, `status`, `health` and `logs segmenter` cover it too.
- On one card, the plan refuses the segmenter with less than 12 GB of free memory; `--force` installs it anyway.
- To add it to an engine install, run the installer again with `--tiers engine,segmenter` in the same folder.
  Running it with `--tiers engine` turns it off again; stop the container it leaves with
  `docker compose stop segmenter`.

#### Clients of the engine

Every call to the engine signs in. The product has its own client, `openprocessor`. Each other app gets one:

| Command | What it does |
|---|---|
| `engine-clients add NAME [--class CLASS] [--in-flight N] [--mount PATH]` | make a client and its secret, and print how the other app connects |
| `engine-clients list` | the clients, their class, calls in flight and mounts |
| `engine-clients check NAME` | the running engine accepts this client's secret and refuses a wrong one |
| `engine-clients rotate NAME` | a new secret; `rotate openprocessor` recreates the engine and its callers together |
| `engine-clients remove NAME` | the client is refused from now on |
| `engine-clients publish [--address IPV4]` / `unpublish` | open or close the engine's signed port on this computer |

The secret is written to `secrets/engine/clients/NAME` (mode 600) and never printed. Another compose project on
this host joins the network `<project>_engine_net` and calls `openprocessor-engine:8001`; nothing needs to be
published.

**Publishing.** `publish` binds port 4620 (`OP_ENGINE_PORT`; the next free port when 4620 is taken) on
`127.0.0.1`, or on one private address of this computer with `--address`, and recreates the engine. Public addresses,
`0.0.0.0` and the range `100.64.0.0/10` are refused. An address that is not loopback needs a certificate:
`fullchain.pem` and `privkey.pem` in `secrets/tls`. A product install with the web app on your network already has
one. On the engine alone, make one:

```bash
mkdir -p secrets/tls-ca && chmod 700 secrets/tls-ca
bash scripts/tls/make_self_signed.sh --ca secrets/tls-ca secrets/tls LAN_ADDRESS
./openprocessor engine-clients publish --address LAN_ADDRESS
```

A port with a certificate speaks TLS, also on loopback. A renewed certificate needs
`./openprocessor restart frame-engine`. Do not forward the port to the internet ([SECURITY.md](SECURITY.md#other-apps-that-use-the-image-engine)).

**Upgrading.** An upgrade from 0.7.0 makes `secrets/engine/` and the product's secret, and recreates the engine and
its callers together. If you edit compose by hand and skip the installer, `up` stops and names the missing file;
`./openprocessor repair` makes it.

### Installer flags

Every flag also has an environment variable (the flag wins).

| Flag | Env var | Meaning |
|---|---|---|
| `--dir PATH` | `OP_INSTALL_DIR` | install directory (default `./openprocessor`) |
| `--adopt-moved-install` | | take over a moved install directory ([Moving an install directory](#moving-an-install-directory)) |
| `--project NAME` | `OP_PROJECT` | compose project name and container prefix (`[a-z0-9][a-z0-9_-]*`, default `openprocessor`) |
| `--version vX.Y.Z` | `OP_VERSION` | pinned release (default: latest published release) |
| `--branch REF` | `OP_BRANCH` | testing install from a branch head: not checksum-verified, not reproducible. Images run by the tag `sha-<first 12 hex of the commit>`; CI does not publish those tags, so tag a local build with it or pass `--image-tag` |
| `--release-dir DIR` | `OP_RELEASE_DIR` | install from release assets built locally by `scripts/release/build_deploy_bundle.sh` (still checksum-verified; needs `--version`) |
| `--image-tag TAG` | `OP_IMAGE_TAG` | run images by tag (prefix `OP_IMAGE_REPO`) instead of `images.lock` digests; local builds only, never pulled |
| `--tiers LIST` / `--all` | `OP_TIERS` | comma list of `core,curation,segmenter,vlm,trainer,cropwright,render,video`, or all of them (`render` is the slideshow render worker; `video` is the video analysis engine, see [Video analysis](#video-analysis); both imply `core`). Or `engine`, alone or with `segmenter`: the image engine with nothing of the product ([The image engine alone](#the-image-engine-alone)) |
| `--accept-deepstream-licence` | `OP_ACCEPT_DEEPSTREAM_LICENCE=1` | your acceptance of NVIDIA's DeepStream license for the `video` tier, which builds its engine image on this machine; an unattended run without it leaves the tier off and says so |
| `--gpu-plan K=V,...` | `OP_GPU_PLAN` | override GPU placement, e.g. `engine=1,segmenter=0,vlm=2,trainer=0,video=0` (the video engine defaults to the media card) |
| `--profile NAME` | `GPU_PROFILE` | model profile: `minimal`, `small`, `standard` or `full` (picked automatically from the free VRAM of the frame engine's card); a re-run keeps the installed one, also with `--gpu-plan`, unless the engine moves to a card too small to hold it |
| `--footprint auto\|tiny\|small\|standard` | `OP_FOOTPRINT` | how much of the host the install uses (default `auto` on a fresh install; a re-run keeps the installed one); see [Footprint](#footprint-tiny-small-or-standard) |
| `--layout auto\|home\|scale` | `OP_LAYOUT` | how the app's processes are packaged: `home` is one combined `api` container (8 containers in all), `scale` one container per queue (needs the `standard` footprint); default `auto`, which is `home` on a fresh install; a re-run keeps the installed one, and a 0.7.0 install keeps its shape; `./openprocessor layout set home\|scale` changes it later |
| `--vlm-remote URL --vlm-model NAME` | `OP_VLM_URL`, `OP_VLM_MODEL` | use a remote OpenAI-compatible VLM instead of the local one |
| `--vlm-key-file PATH` | `OP_VLM_KEY_FILE` | API key for the remote VLM (stored in `secrets/vlm/`, never in `.env`) |
| `--transcribe-url URL` | none | your OpenTranscribe server's own address, no `/api`; written as `OP_TRANSCRIBE_URL`, kept on a re-run |
| `--transcribe-token-file PATH` | none | its service token (scopes `media:submit`, `media:read`, `media:delete`); copied to `secrets/transcribe/token` (mode 600, never printed) and `OP_TRANSCRIBE_TOKEN_FILE` is set |
| `--vlm-model-id ID` | `OP_VLM_CATALOG_ID` | choose a VLM catalog entry explicitly |
| `--bind ADDR` | `OP_BIND_ADDRESS` | publish address for the API and backend ports (default `127.0.0.1`); see [Network access](#network-access) |
| `--local-only` | | keep Cropwright on `127.0.0.1` too; also switches an existing LAN install back |
| `--lan` | | publish Cropwright on every interface; switches an existing `--local-only` install to the LAN (a plain re-run keeps what is installed) |
| `--tls-cert FILE` / `--tls-key FILE` | `OP_TLS_CERT_FILE` / `OP_TLS_KEY_FILE` | your own certificate and its key for the LAN address, both or neither (copied to `secrets/tls`, HSTS on); without them a certificate signed by a local authority is made |
| `--port-base N` | `OP_PORT_BASE` | move the whole 46xx port block to `N..N+14`; Cropwright (5184 by default) moves to `N+584` |
| `--data-dir DIR` | `OP_DATA_DIR` | keep the database, queue and upload-store data under `DIR` (absolute path, ideally an SSD): written to `.env`, the folders created if missing with the store owned by uid 1000 |
| `--source-root DIR` | `OP_SOURCE_ROOT_HOST` | the host folder your photos are read from, mounted read-only at `/data/source` (absolute path; default `./data`) |
| `--extra-source-root ALIAS=DIR` | `OP_SOURCE_EXTRA_ROOTS` | one more photo folder (a second drive, a share), mounted read-only into every service that reads sources; repeat the flag for each folder, or list `alias=/host/folder,...` in the variable (see [More than one source root](#more-than-one-source-root-and-your-own-compose-overrides)) |
| `--model-cache DIR` | `OP_MODEL_CACHE_DIR` | one host folder for the downloaded model files: the Hugging Face hub cache (`DIR/huggingface`), the vLLM cache (`DIR/vllm`), the source weights (`DIR/pytorch_models`) and the engine build caches (`DIR/tensorrt_timing`, `DIR/prepared`, `DIR/engines`); installs that name the same folder share one copy (absolute, or relative to the install folder; default `./cache`, so `./cache/pytorch_models`). The engines an install serves (`./models`) and `./data` stay per install. Refused when it is a file or the folder is not writable by you |
| `--model-store DIR` | `OP_MODEL_STORE_DIR` | a host folder of downloaded model files to read and never write: `pytorch_models/`, `huggingface/`, `vllm/` and `sam3/`, mounted read-only; an absolute path outside the install folder and the model cache; default unset. Refused when one of the four folders is missing |
| `--offline-models` | `HF_HUB_OFFLINE` | the API, the segmenter and the VLM make no call to the Hugging Face hub and read the cache only; every pinned model revision must already be cached |
| `--storage local\|bucket\|local-s3` | | where the product keeps its own files, chosen once (see [Where the product keeps its own files](#where-the-product-keeps-its-own-files)); default local folders |
| `--storage-url s3://NAME` | `OP_STORAGE_URL` | the bucket, with `--storage bucket` (the name only, no path) |
| `--storage-endpoint URL` | `OP_STORAGE_S3_ENDPOINT` | the S3 server address when the bucket is not AWS; a plain `http://` one needs your consent (type `http`, or `OP_ALLOW_HTTP_STORAGE=1` unattended) |
| `--storage-access-key-id-file PATH`, `--storage-secret-key-file PATH` | | the bucket's keys as mode-600 files, both or neither (neither: an instance role); stored under `secrets/storage_s3/`, never in `.env` or argv |
| `--upload-direct`, `--no-upload-direct` | `OP_UPLOAD_DIRECT` | the browser and the upload tool send photos straight to the bucket, not through the API; needs `--storage bucket` or `--storage local-s3` (refused with local folders). `--no-upload-direct` turns it off on a re-run |
| `--s3-public-endpoint URL` | `OP_STORAGE_S3_PUBLIC_ENDPOINT` | with `--upload-direct`: the S3 address the browser reaches when it is not the storage endpoint. With `--storage local-s3` it defaults to `http://127.0.0.1:<S3_LOCAL_PORT>` (the bind address when you set one); a plain `http://` one needs the storage endpoint to be plain `http://` too |
| `--with-monitoring` | `OP_WITH_MONITORING` | add Prometheus, Grafana, Loki and Alloy (default-open dashboards) |
| `--sample-data` | `OP_SAMPLE_DATA` | fetch the public COCO sample after the install |
| `--serve pe\|mobileclip` | `OP_CORE_ENCODER` | with `--encoder both`, the encoder that serves (written to `.env`); with `pe` or `mobileclip` it must equal that encoder; without it the encoder already in use serves, else `pe` |
| `--encoder pe\|mobileclip\|both` | `OP_CORE_ENCODER` | the library's image encoder (see Encoders above); `mobileclip` and `both` are your acceptance of Apple's research license for MobileCLIP2-S2; written to `.env`, and `both` is recorded in `.install/state.json` |
| `--executor auto\|rust\|tensorrt` | `OP_FRAME_ENGINE_EXECUTOR` | which executor runs the models' networks (see Weights, then engines above); `rust` skips the `engines` group; written to `.env`, a re-run keeps it |
| `--no-faces` | `OP_FACES_ENABLED=false` | turn the face models off: no face detection or embedding, the `faces` model group is skipped (written to `.env`) |
| `--backup-dir` | `OP_BACKUP_DIR` | folder of the default backup place (absolute; another disk than the database); written to `.env`, so every `backup` command uses it; a re-run keeps it |
| `--skip-models` | | do not install model weights (the model groups and the segmenter's SAM 3 files; run `./openprocessor models install` later); the API answers 503 until then, the install still exits 0 and says so. The rest starts without `depends_on` gating on the API; the per-model READY checks are skipped, a dead API or an unreachable database still fails the install |
| `--no-start` | | configure and pull only; start nothing. An upgrade run this way is finished with `./openprocessor start`, which imports the settings that moved out of `.env`; other commands that start services wait until then |
| `--unattended` | `OP_UNATTENDED` | never prompt (automatic when there is no terminal) |
| `--dry-run` | `OP_DRY_RUN` | print every state-changing command and run none |
| `--force` | | accept a GPU plan the hardware check refused |
| `--force-existing-dir` | | install into a non-empty directory this installer did not create (its files are backed up first) |
| `--accept-lost-files` | `OP_ACCEPT_LOST_FILES=<project>` | go on with a new `.env` or calendar key although the old one is missing beside existing data; without it the run stops (exit 9), changes nothing and says what is lost. Never for a password: see "A lost settings or password file" |
| `--yes` | | confirm a destructive step (uninstall, rollback, upgrade) without a prompt; `--unattended` implies it. A missing terminal alone is never consent |
| `--cpu` | `OP_FORCE_CPU` | no GPU: explains why and exits 4 (there is no CPU inference path) |
| `--repair` | | re-verify files, re-pull missing images, re-run failed model groups, at the installed version |
| `--rollback` | | restore the newest backup of a different version (see below) |
| `--uninstall` | | stop and remove the containers; add `--purge-volumes`, `--purge-data`, `--remove-images` to delete more |
| `--reset-hf-token` | | ask for a new HuggingFace token |

The encoder of the core routes (`/embed`, `/analyze`, `/search`, core `/ingest`) is `OP_CORE_ENCODER` in `.env`: `pe` (the default, Apache-2.0 weights) or `mobileclip` (Apple's research license). The core library holds one encoder's vectors, so once it holds photos a change refuses the start (`db-migrate` stops and the stack does not come up) until the core photos are erased (`DELETE /query/image/{image_id}`) and sent again. A switch to `mobileclip` is also refused, before anything changes, while the frame engine does not list its two encoders as `READY` (a default install holds only the files of the groups it installed): `db-migrate` stops with the models named and the command `./openprocessor models install --only mobileclip`. `/ready` answers 503 for an active encoder whose model files are missing. Workspaces (curation projects) always use PE; every library follows this setting, and changing it is a re-embed per library (the `--encoder` section above), not a re-ingest.

Consent variables for unattended runs:

| Variable | Allows |
|---|---|
| `OP_ALLOW_PUBLIC_BIND=1` | a non-loopback `--bind` |
| `OP_ALLOW_EXTERNAL_VLM=1` | a `--vlm-remote` URL outside private address space (crops leave the host) |
| `OP_CONFIRM_PURGE=<project>` | `--purge-volumes` / `--purge-data` |
| `OP_CONFIRM_PURGE_SECRETS=<project>` | also deleting `secrets/` during a purge |

Other variables: `OP_GH_REPO` (the GitHub `org/repo` to install from),
`OP_IMAGE_NAMESPACE` (Docker Hub namespace, default `davidamacey`),
`OP_ARTIFACT_BASE_URL` / `OP_RAW_BASE_URL` (https mirrors), `OP_DOCS_URL`,
`OP_HEALTH_TIMEOUT` (cap in seconds on each health wait), `OP_READY_TIMEOUT` (seconds the installer and `./openprocessor start` wait for the models to load, default 3600), `OP_READY_STALL_S` (the wait also ends when no model is loading and nothing has changed this many seconds, default 600; like `OP_READY_TIMEOUT` it is read from the shell, not from `.env`). The header of
`setup-openprocessor.sh` lists them all.

### Where the product keeps its own files

The uploaded photos and everything the product makes from them (thumbnails, crops, exports, training
files, prepared video) live in local folders by default. Choose once, at install, to keep them in a
cloud bucket instead, or in the local S3 server of the compose profile `s3local`:

```bash
# a cloud bucket (the keys are files, mode 600; leave both out to use the machine's role)
./setup-openprocessor.sh --storage bucket --storage-url s3://my-photos \
  --storage-access-key-id-file ./key_id --storage-secret-key-file ./secret_key
# an S3 server that is not AWS
./setup-openprocessor.sh --storage bucket --storage-url s3://my-photos --storage-endpoint https://s3.example.org
# the local S3 server: a bucket "openprocessor" on this host, random keys
./setup-openprocessor.sh --storage local-s3
```

`./openprocessor config show` starts with one `storage:` line and one `upload:` line (`through the API`, or
`direct to the bucket` with the address the browser reaches). Direct upload is a second choice on top of a
bucket: add `--upload-direct` (and `--s3-public-endpoint URL` when the browser reaches the bucket at another
address than the product does). The storage of an installed product cannot
be switched: export your datasets, install fresh, import them. The bucket must be private and never
versioned, needs a lifecycle rule for `incoming/` and for unfinished multipart uploads, and, only for
direct upload, a CORS rule with the origin of your frontend, the methods `POST` and `PUT` and
`ExposeHeaders: ETag`. The bucket layout, what never moves and the rules are on
[Storage and sizing](docs-site/docs/operations/storage.mdx#where-the-product-keeps-its-own-files).

### Network access

Cropwright is reachable on your LAN by default, for homelab or
small-business use. The API itself stays bound to 127.0.0.1. On a LAN bind,
people sign in to Cropwright with their own accounts (an administrator adds them). Pass `--local-only` to opt out and keep
everything on 127.0.0.1.
`--bind <ip>` publishes the backend ports after a typed `expose` (unattended: `OP_ALLOW_PUBLIC_BIND=1`).
The login, the bind rules, `OP_UI_BIND_ADDRESS` and `OP_GATEWAY_SUBPATHS` are in
[Security and network exposure](docs-site/docs/deployment/security.mdx#lan-access-from-the-one-line-installer);
the policy is [SECURITY.md](SECURITY.md). Do not port-forward any of these ports to the public internet; use a reverse proxy with authentication for remote access.

**Passwords.** A password is the shortest length to 256 characters (the shortest length is a server setting, Settings > Server settings > Sign-in, from 8 to 64 and 8 by default, which suits a closed home network). Raise it to 15 for an install that is open to the public. A new password is also checked against `src/domain/common_passwords.txt` when that file exists; the repository does not ship one, and the API logs at start that there is none. The test kits (`scripts/bench`) give the people they make one generic password, `openprocessor-test` unless `OP_TEST_PASSWORD` is set.

To open a share link from outside your home network, set `OP_PUBLIC_URL` to the address people open and put Tailscale Serve, or one outer proxy with automatic certificates, in front of Cropwright; never forward the API port. The installer's consent for a non-loopback bind says that anyone who holds a share link can open it from wherever that address is reachable. The steps are in [Remote access and share links](docs-site/docs/deployment/remote-access.mdx), and the admin's Remote access page checks them.

### Use it from other computers on your network

The web app (Cropwright) is published on every network interface by default, the way a homelab or a small office
wants it; the API, the frame engine, the database and every other service stay on `127.0.0.1` (`OP_BIND_ADDRESS`), and the
web app's own nginx is the only way in: the API answers only to a signed-in person. See where it is published and
switch between "this computer only" and "my network" with no file edit:

```bash
./openprocessor network status      # where it is published, each LAN address, OP_PUBLIC_URL, the certificate
./openprocessor network lan         # every interface (or: lan --address 192.168.1.20 for one)
./openprocessor network local       # this computer only again
```

`network lan` and `network local` write `OP_CROPWRIGHT_BIND_ADDRESS`, `OP_PUBLIC_URL` and the certificate, recreate
`cropwright`, `api` and, on the scale layout, `api-py` (a restart does not apply a changed publish address) and run the installer's health
checks of the web app. They never change `OP_BIND_ADDRESS`. At install time `--lan` does the same for an existing
`--local-only` install and `--local-only` switches a LAN install back; a plain re-run keeps what is installed.

**Why https.** A browser keeps the sign-in cookie only over https (or on `localhost`), and the API accepts a sign-in
only from the address in `OP_PUBLIC_URL`. So a web app on the network needs a certificate that names the address
people type, and that address as `OP_PUBLIC_URL`. Both are made for you: the certificate in `secrets/tls`
(`fullchain.pem`, `privkey.pem`) names every LAN address of this computer and its host name, and `OP_PUBLIC_URL`
becomes `https://<address>:<port>` (the first LAN address; `network lan --address ADDR` or `--url https://host:port`
choose another, for example a host name your router resolves). Cropwright's nginx serves the certificate on the one
published port and turns a plain `http://` request to it into a redirect to `https://`; it has one certificate, so a
browser that opens a bare IP address (it sends no server name) gets it too. Open the **https** address.

**Phones need nothing installed.** The Cropwright phone app trusts this server by the key of its certificate, which the
connect code on the library's Phones page carries (`OP_TLS_PIN_SHA256`, set by the installer); the web app also serves
the public certificate at `/trust/ca.pem` for a phone browser that should stop warning.

**Trust the certificate once (computers).** The certificate is signed by a local authority this install made
(`secrets/tls-ca/ca.pem`; its key `ca.key` is mode 600 and never leaves the folder). Until a device trusts
`ca.pem` its browser warns. Copy `ca.pem` to each device (for example `scp server:/path/to/install/secrets/tls-ca/ca.pem .`)
and add it as a trusted certificate authority: Windows, double-click it and install it in "Trusted Root Certification
Authorities"; macOS, add it to the System keychain and set it to Always Trust; iOS, open the file, install the
profile and enable it under Settings, General, About, Certificate Trust Settings; Android, Settings, Security,
Install a certificate, CA certificate; Firefox keeps its own list (Settings, Privacy and Security, Certificates, View
Certificates, Authorities, Import). Trust it once: a later certificate (a new address, the 825 days ending) is signed by the same
authority and needs nothing more on the device. HSTS stays off for a certificate made here, and passkeys need a
certificate from a public authority.

**Your own certificate.** Give a certificate and its key instead, from a public authority or your own:

```bash
./openprocessor network lan --tls-cert fullchain.pem --tls-key privkey.pem
./setup-openprocessor.sh --lan --tls-cert fullchain.pem --tls-key privkey.pem   # at install time
```

Both files are copied to `secrets/tls` (mode 644 inside the mode 700 `secrets/`: nginx runs as uid 101 and reads
them through a bind mount); `OP_TLS_CERT_FILE` and `OP_TLS_KEY_FILE` name the same two files. The installer turns
`OP_TLS_HSTS` on for a certificate you supplied. `network local` keeps it (the port keeps speaking https); one made
here is removed and the web app is plain `http://localhost:<port>` again.

If this computer's address changes (DHCP), run `network lan` again: it makes the certificate again for the new
address and moves `OP_PUBLIC_URL`. An address you set yourself (a host name, an https address you chose) is never
replaced. Never port-forward the port to the internet; for remote access see
[Remote access and share links](docs-site/docs/deployment/remote-access.mdx).

### Sign-in, HTTPS and single sign-on

Everyone signs in. The installer makes the **install owner** (the first account) and, when the stack is healthy,
prints the owner's one-time setup link: open it, choose a password (or a passkey) and you are in. Run
`./openprocessor user setup-link` for a fresh link if you lost it; `./openprocessor user reset-link EMAIL` does the
same for any other person, the owner included. The owner's link comes only from the server's terminal. An install without the web app
(no `cropwright` tier) and without `OP_PUBLIC_URL` has no page to open: the command still makes the link and
prints its token with the two API calls that redeem it at this install's own API address (`GET` and
`POST /curation/auth/setup/{token}/password`), and the line that adds the web app or sets `OP_PUBLIC_URL`. The built-in
library and the inference routes that store results belong to the install owner; other people get their own
libraries. The commands, in one place:

```bash
./openprocessor user list                    # everyone: email, name, role, state, last sign-in
./openprocessor user disable ben@example.test   # stop a person's way in, end their sessions and keys
./openprocessor user enable ben@example.test
./openprocessor user sessions-revoke ben@example.test
./openprocessor user reset-link ben@example.test   # a new one-time link (72 hours) to set a password
```

No command takes a password: a person chooses theirs on the page the link opens. The owner cannot be disabled
from the command line (so the install cannot lock itself out); a lost owner password is `user setup-link`.
Anyone with shell access to the server can do all of this, as they can read every file (SECURITY.md,
[What accounts do and do not protect](SECURITY.md#what-accounts-do-and-do-not-protect)).

**The address people open.** When the ports are published beyond this computer (`--bind`, or the LAN bind of
Cropwright), set `OP_PUBLIC_URL` to the one address people open, an origin such as
`https://photos.example.test:5184`. The installer asks for it (unattended: `OP_PUBLIC_URL=...`) and the API
refuses to start without it on a published bind.

**HTTPS: three ways to a trusted certificate.** A password sent over plain `http://<lan>` crosses your network in
clear text. Pick one:

1. **Your own certificate.** Put `fullchain.pem` and `privkey.pem` in `secrets/tls` and re-run
   `./setup-openprocessor.sh --repair`. The installer turns `OP_TLS_HSTS` on for a certificate you supplied.
2. **A reverse proxy that gets certificates itself** (Caddy, Traefik, or Tailscale Serve with its automatic
   certificate) in front of Cropwright; point `OP_PUBLIC_URL` at the proxy's address and set `OP_TRUSTED_PROXIES`
   to the proxy's address range so the API believes its forwarded headers (Cropwright's own nginx is trusted by
   default; a proxy you add in front of it is not).
3. **A certificate from a private authority** you already trust on your devices (for example your own small CA),
   used as in (1).

The installer can also make a certificate signed by a local authority (`scripts/tls/make_self_signed.sh --ca`; see
[Use it from other computers on your network](#use-it-from-other-computers-on-your-network)): browsers warn until a
device trusts the authority once, and **passkeys will not work** with it, so it keeps `OP_TLS_HSTS` off.

**Single sign-on (OpenID Connect).** Set the issuer and the client id in Settings > Server settings > Sign-in
(an administrator's `PATCH /curation/admin/settings` does the same) and put the client secret in the
file `OP_OIDC_CLIENT_SECRET_FILE` names (never in `.env`). Register the redirect address
`<OP_PUBLIC_URL>/curation/auth/oidc/callback` with the provider, ask for the scopes `openid email profile`, and
send a groups claim if you want administrators (the role claim and the administrator group are settings of the
same section). While the role claim is set, a sign-in whose token has no such claim counts as a person in no group, and a
provider such as Dex leaves the claim out for exactly that person: they become a user at that sign-in (the owner
is never changed). The provider's addresses must be https (the setting `oidc_allow_http` allows a provider on a private network). Password sign-in can be turned off only while the provider is set and answers; if everyone is locked out, `./openprocessor user password-sign-in on` turns it back on from the server's terminal. Providers that work the
same way: Authelia, Authentik, Pocket ID and Keycloak; in each, make an OpenID Connect client (confidential,
authorization code with PKCE) and copy its issuer address, client id and secret.

**Upgrading.** The installer takes the restore point (chapter 11's `backup now`) before it migrates, makes the
service keys, and prints the owner's link only while the owner has not set up. If you put your own reverse proxy in
front of Cropwright, set `OP_TRUSTED_PROXIES` (the installer does not).

### Control-plane-only mode (removed in 0.7.0)

`--control-plane-only` (and `OP_CONTROL_PLANE_ONLY`) no longer exists. Every service needs its
dependencies: the API starts while the frame engine loads its models, but every route that needs the engine answers 503 `engine_unavailable` until it serves, so a stack without it cannot work.
The installer and `./openprocessor` refuse the flag, and an upgrade of an install that was made
with it stops before changing anything. Install on a host with an NVIDIA GPU and the NVIDIA
container runtime, or stay on 0.6.0.

### The control plane: PostgreSQL, Valkey and the workers

Since 0.7.0 the stack has a control plane. Every service requires PostgreSQL and Valkey, and `/ready` answers 503 naming the one that is down.

| Service | What it does |
|---|---|
| `postgres` | PostgreSQL 18: projects, classes, configs, jobs, events, spaces, partitions, and the record of the photos, items, vectors and text. Internal only (no published port) |
| `valkey` | The Celery broker and event wake-ups. Internal only, password required |
| `volumes-init` | One-shot: creates the folders in the state and store volumes before any service mounts them (a fresh install's parallel first mounts raced on the copy into an empty volume); every service that mounts either volume waits for it |
| `db-migrate` | One-shot: applies the Alembic revisions, then makes the built-in `core` library and its vector tables; the API and the workers wait for it and exit at another schema revision |
| `jobs-worker`, `interactive-worker`, `periodic-worker`, `open-vocab-worker`, `jobs-beat` | Celery workers and the beat scheduler (one beat replica). Scale layout; on the home layout they are processes of the combined `api` container (see [Layouts](#layouts-home-and-scale)) |
| `cluster-worker` and the stream and auto-label workers | profile `curation` |
| `flower` | Celery monitor on port 4615 (profile `monitoring`, bound to `OP_BIND_ADDRESS`) |

**Secrets.** The installer creates `secrets/postgres/` (`super_password`, `owner_password`,
`app_password`, `vector_password`), `secrets/valkey/ and`secrets/flower/` as the installing user, mode 600 in 700
directories, and never rotates an existing file. Each service mounts only the files it needs:
the application password goes to the API and the workers, the owner password to `db-migrate` and
the backup task, the superuser password to PostgreSQL, the vector password (the role that makes the per-space vector
tables) to `db-migrate`. A password is a file, never an
environment value. Back up`secrets/` together with the PostgreSQL volume: a restore needs both. Compose reads the folder
from `OP_SECRETS_DIR` (default `./secrets`); set it to share one secrets folder with a git worktree.

**Connections.** PostgreSQL runs with `max_connections` from `OP_PG_MAX_CONNECTIONS` (default
400). The deployment's total is every API process (`API_WORKERS * OP_API_REPLICAS`, each taking
its share of `OP_DB_API_CONNECTIONS_TOTAL`, see [API worker count](#api-worker-count)) plus every
Celery child process of every worker replica plus the beat and the migrate step. Size the
setting above that sum; when raising it is not wanted, add the PgBouncer overlay (in a source checkout; the install bundle does not ship it, and it pulls a third-party image that `images.lock` does not pin):

Set `OP_DB_POOLER=pgbouncer` in `.env`, then run `./openprocessor start` (or `make up`): the
overlay `deploy/compose/docker-compose.pgbouncer.yml` joins the compose file list on the scale
layout, so every later start keeps it. It puts PgBouncer in transaction mode in front of every
pooled connection; the beat lock and `db-migrate` keep a direct connection because
session advisory locks need a session.

**Encrypted database connections.** `OP_DB_SSLMODE` takes libpq's six values
([libpq SSL support](https://www.postgresql.org/docs/18/libpq-ssl.html)); the default `prefer` encrypts
only when the server offers TLS and checks nothing, which suits the bundled PostgreSQL on a private
network. `require` always encrypts; `verify-ca` also checks the certificate chain; `verify-full` also
checks the host name and is the mode for a managed service such as Amazon RDS. The processes hand
`OP_DB_SSLMODE` to libpq, which reads its roots from `PGSSLROOTCERT` or `~/.postgresql/root.crt` (Amazon
publishes a bundle per region, see [Using SSL/TLS to encrypt a connection to a DB instance](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/UsingWithRDS.SSL.html)).
Client certificates are not supported yet.

**Library backup.** `./openprocessor backup` copies the library to places you choose, with
[restic](https://restic.readthedocs.io/en/stable/) (encrypted, deduplicated, one repository per place). The installer
makes the default place `local`, a folder at `OP_BACKUP_DIR` (default `./library-backup`; point it at a disk other
than the PostgreSQL volume's; give it to the installer as `--backup-dir DIR` or `OP_BACKUP_DIR`, which it writes to `.env`: a value left in your shell alone is forgotten and later `backup` commands would use the empty default folder), and prints the recovery sheet. The Backup page of the web app sets the schedule,
retention and what is included; the server's terminal does what the page cannot (credentials never cross the API):

```bash
./openprocessor backup init                       # the default place and the recovery sheet (safe to repeat)
./openprocessor backup target add NAME --repository s3:HOST/BUCKET [--create]   # asks for the passwords on the terminal
./openprocessor backup target password NAME --file PATH   # use an existing repository's password file (a new machine)
./openprocessor backup now|verify|list [--target NAME] [--offline]
./openprocessor backup restore <run id|latest> [--target NAME] [--yes] [--offline [--fresh]]
./openprocessor backup recovery-sheet
./openprocessor backup maintenance status|resume
```

The recovery sheet names a local place by its folder on this computer (`OP_BACKUP_DIR`, or `./library-backup` in the install folder), the folder to copy to a new machine; a bucket or `rest:` place is named as it was added.

A second place on a NAS: mount the share on the server, set `OP_BACKUP_NAS_DIR=<its absolute folder>` in `.env` (it
adds `deploy/compose/docker-compose.backup-nas.yml`, which gives the backup worker the folder at `/backup/nas`) and run
`./openprocessor backup target add nas --repository /backup/nas/repository --create`. The installer, `start` and
`backup target add` refuse unless the folder is on a mount of its own, not the install's disk, so a share that is
not mounted never gets a repository written into its empty folder.

`--offline` is for a stopped stack and is refused while the API answers (one runner only; run `./openprocessor stop` first). A `backup restore --offline` that is refused before it changed anything (an unknown restore point id, `--fresh` over a library that holds photos) says so, and `./openprocessor start` brings the library back as it was. One that fails part way leaves the stack stopped, because the library may be only partly restored: read `./openprocessor backup maintenance status`, fix the cause and run the same command again, or `./openprocessor start` to go on with the library as it is. A restore builds the
chosen copy beside the live database, then swaps the two; the old database is kept until you discard it or undo the
restore. Every upgrade takes a restore point first and stops without changing anything when it fails. The recovery
point is the copy you pick; there is no point-in-time recovery in 0.7.0.

*Copied by default:* the database (projects, photos, claims, labels, clusters, vectors, faces, recognized text,
configuration), the state files (dataset imports, uploads of workspace projects, training runs, bake-off results) and the
promoted models' ONNX files. *Copied when you switch it on:* uploaded originals, folders of originals you name, the
`.env` and compose files. *Never copied:* `secrets/` (you keep it: the recovery sheet lists the files), thumbnails, previews
and crops (made again on a view), prepared video versions, exported zips and print files (made again by their jobs),
`events`, model files, Valkey and monitoring data. Photos in a bucket store are checked for presence, not copied;
turn on the bucket's versioning and replication.

**The 3-2-1 rule** (three copies, two kinds of media, one off site; stated on the Immich
[backup page](https://docs.immich.app/administration/backup-and-restore)) applies to your photo folders too, which the
product reads and never writes: back them up with your own tool. Phone to folder: a sync app (for example Syncthing or
your phone's own folder sync) that writes into a folder the library imports from, so the phone is copy one and the folder
copy two.

**A new machine.** Keep a copy of each place's `secrets/backup/NAME/repository_password` (and the access files of a
bucket or server) off the server; the recovery sheet lists them. On the new machine: mount the disk or bucket, run the
installer as for any new install (it makes its own `local` password and leaves an existing file alone; a folder that is
not empty is refused without `--force-existing-dir`, so do not pre-fill it), then
`./openprocessor backup target add NAME --repository URL` for any place other than `local`, give every place the OLD
password with `./openprocessor backup target password NAME --file PATH` (it copies the file over
`secrets/backup/NAME/repository_password`, mode 600, keeps the replaced one beside it as `repository_password.replaced-<time>`,
and prints no secret), stop the stack's API, and run
`./openprocessor backup restore latest --offline --fresh [--target NAME]`. The backup holds the library data (the database and the install's own files), not your original photo folders: back those up separately and put them back at the same paths before you open the library, or every thumbnail answers `source_missing`. restic opens the repository with that file
([RESTIC_PASSWORD_FILE](https://restic.readthedocs.io/en/stable/030_preparing_a_new_repo.html)); a wrong password is
`wrong password or no key found`. A password lost is
data lost ([restic encryption](https://restic.readthedocs.io/en/stable/070_encryption.html)). Hosts that share the
state volume over a network file system may see maintenance mode a second late: keep the volume on the host that restores.

**A lost settings or password file.** When data exist but `.env`, `secrets/postgres/super_password`,
`secrets/library/token_key` or `secrets/backup/local/repository_password` is missing or empty, the installer, `start` and
`backup init` stop before they change anything and name the file: a new one would not fit the old data. Put your copy
back (`.env` is in every `backups/<time>/` folder; `secrets/` only where you saved it). To start anew beside the old data,
which stay as they are, install with another `--dir` and `--project` (and another `--data-dir`, if you use one). Without the password of the default backup place its
copies stay locked: rename its `repository` folder, then run `./openprocessor backup init` and the installer to begin new
ones (the installer alone when the database is gone too).

**An old library in the way.** A first install that was given up, or a folder deleted by hand, leaves its database
behind, and a new install with the same project name stops at it. Installing with another `--dir` and `--project` (and another
`--data-dir`, if you use one) always works and touches nothing. To delete the old library instead, photos and labels included, first make sure that it is not in use:
an OpenProcessor in another folder keeps its data under the same project name, also while it is stopped. Then, with
`openprocessor` replaced by the project name the message shows:

```bash
docker ps -aq --filter label=com.docker.compose.project=openprocessor | xargs -r docker rm -fv
docker volume ls -q --filter label=com.docker.compose.project=openprocessor | xargs -r docker volume rm
```

With `--data-dir`, the database and the photos are in that folder, and only you can delete it: check that no other install
uses it.

**Several hosts.** Job state, events and claims are in PostgreSQL and Valkey, so API and worker
replicas can run on more than one host against one control plane. They need a shared POSIX volume
for the state directory, exports and `data/projects`. The GPU-arbiter overlay is
single-host (it needs the local Docker socket).

**Upgrades are stop-the-world in 0.7.0:** old and new processes never run together, and
`./openprocessor upgrade` stops everything first. A later release is planned to write its migrations as
expand-then-contract so that a rolling upgrade becomes possible. A PostgreSQL major version moves only
with a release, through `backup now` and `backup restore`.

**Things to know.** Messages for a queue whose profile never started stay in Valkey after the
reaper fails their job; start the profile (`./openprocessor curation up`) and run the job again. A user of the GPU-arbiter overlay
must re-apply it: the Docker socket is now mounted only into `gpu-arbiter-worker`.

### Layouts: home and scale

The footprint sets sizes. The **layout** (`OP_LAYOUT`, `--layout auto|home|scale`) sets how the app's
processes are packaged into containers. Both layouts run the same images, the same task routes and the same
database; only the packaging differs.

| Layout | Containers | For |
|---|---|---|
| `home` | 8 always on | one machine of any size. A fresh install gets this (`--layout auto` is `home`) |
| `scale` | 19 always on with the default tiers, about 30 with the common ones | an operator who wants each kind of work to scale on its own. Needs the `standard` footprint |

**Home.** The eight containers are `postgres`, `valkey`, `frame-engine`, `api`, `backup-worker`, `cropwright`,
`phone-upload` and `backup-verify-db`. The combined `api` container runs the front (the Rust server on port 4603), the
Python API (uvicorn), two Celery workers (`worker` for the bulk queues, `worker-fast` for `interactive`,
`periodic` and `media_remux`) and the beat scheduler, under s6-overlay. With the `curation` tier it also runs the
two stream workers (`curation-detection` and `curation-vlm`). The container keeps the name `api` and the port,
and answers to the name `api-py` on the compose network. `backup-worker` stays its own container so the
database owner and superuser passwords and the backup repository secrets are never mounted into the combined one
([SECURITY.md](SECURITY.md#the-combined-container-of-the-home-layout)).
Merging containers saves per-container overhead and an image pull, not memory: the processes are the same.

**Scale.** One container per queue, as in 0.7.0: `api` (the front), `api-py`, one worker per queue, `jobs-beat`, and
the curation workers with their tier. This is the layout for several workers per queue and for the Helm chart
(`deploy/helm/openprocessor`, the multi-node form of it; the installer does not install the chart).

**Throughput.** A home install on a large host runs two Celery workers where scale runs one container per queue, so
bulk work such as thumbnails, library scans and clustering finishes more slowly than on scale. The `standard` home
sizing is proposed and not yet measured; the measurement wave records the photos-per-minute difference. A
service operator who needs the throughput chooses `scale`.

**Choosing and changing.**

- A fresh install is `home`. `--layout scale` needs `--footprint standard` and is refused (exit 2) with `tiny` or
  `small`. On the home layout `MEDIA_GPU_ID` follows `API_GPU_ID`: the combined container uses one card.
- A re-run keeps the installed layout. An install from 0.7.0 keeps its shape (`tiny` and `small` become `home`,
  `standard` becomes `scale`); a `scale` install is shown a one-line hint about `layout set home`.
- `./openprocessor layout` shows the layout. `./openprocessor layout set home|scale [--wait] [--timeout SECONDS]`
  re-runs this install's installer with the layout, which stops the containers the new layout does not run, starts
  the new set and waits until the API answers. No data moves: volumes, the database and the queue are the same.
  It is refused while a training, probe or bake-off run holds the GPUs and while any job runs, unless `--wait`
  (bounded by `--timeout`, default 1800 s). Going back is `layout set` again.
- The PgBouncer overlay is for scale: the installer refuses it on `home` (the combined container talks to PostgreSQL
  directly, and the beat's lock needs the direct host).

**Restart and reload on home.** `./openprocessor restart api` (or `restart` with any member name) recreates the
container: all members stop in order, which takes up to 260 s, and the web app is down meanwhile. It applies a
changed `.env` key or mount. `./openprocessor reload MEMBER` (`front`, `api-py`, `worker`, `worker-fast`, `beat`,
`curation-detection`, `curation-vlm`) restarts one process inside the container and applies code edits only.
`./openprocessor status` prints one line per member, and `./openprocessor logs api` carries every member's lines,
each tagged with a `member` field.

**If the combined container will not start.** A retired setting in `.env` stops it with a nonzero exit code, and its
log names the variable. Fix `.env`, then `./openprocessor restart api`.

### Footprint: tiny, small or standard

The footprint is the host-wide size of the install: how many containers run, how much memory the database,
the queue and the API may take, and whether the frame engine unloads idle models. It is `OP_FOOTPRINT` in `.env`.

| Footprint | For | Needs at least | Layout |
|---|---|---|---|
| `tiny` | a laptop or a small homelab | 7 GiB of RAM for Docker, 3.2 GiB free VRAM on the frame engine's card | home layout; idle models unloaded after 300 s, staged ingest |
| `small` | a homelab or a small cloud box | 14 GiB of RAM, 7 GiB free VRAM | home layout |
| `standard` | a workstation or a large cloud box | 28 GiB of RAM, an 8 GiB card | the home or the scale layout (see [Layouts](#layouts-home-and-scale)) |

`--footprint auto`, the default on a fresh install, picks the largest one the host holds: the RAM Docker gets
(`MemTotal`, which under WSL2 is the WSL VM's limit, not the laptop's) and the free VRAM of the frame engine's card. A host
below even `tiny` is refused with exit code 4 and the sentence names the short resource; `--force` installs anyway.
An explicit `--footprint` below its floors is refused the same way. On WSL2 the refusal prints the `.wslconfig`
line that gives the VM the memory. The install prints a `FOOT` line with the choice, and the `OFF` line names what
the footprint leaves out. A card with too little memory for PE-Core still needs `--encoder mobileclip`, your
acceptance of Apple's license, as on any install. A re-run or an upgrade keeps the installed footprint; an install
made before footprints existed stays `standard`. A `tiny` or `small` footprint cannot be combined with the Docker-socket GPU
arbiter (`OP_GPU_ARBITER_CONTAINERS`): the installer refuses it with exit 4.

The footprint's values (worker counts, PostgreSQL and Valkey memory, the idle unload time and, on a card with less
than 11 GiB free, a start list of the text encoder alone) are written by the installer to `.install/managed.env`; a
value you set in `.env` wins. `./openprocessor footprint` shows the footprint, its layout and the
values in force, and `./openprocessor footprint set tiny|small|standard|auto` re-runs the installer with it,
rewrites the values and restarts the services; it is refused while a training, probe or bake-off run holds the GPUs. In a checkout, `./scripts/setup.sh --footprint=tiny|small|standard`
writes the same values into a new `.env`. The numbers are proposals until the measurement wave replaces them
([Deployment and GPU sizing](docs-site/docs/deployment/gpu-sizing.mdx)).

### API worker count

`API_WORKERS` in `.env` is the one knob. Compose passes it to the `api-py` service (the Python API behind the Rust front on the API port) as `WEB_CONCURRENCY`, which uvicorn
reads for its worker count ([uvicorn settings](https://www.uvicorn.org/settings/)); the image itself runs one worker
when `WEB_CONCURRENCY` is unset. The installer writes `min(nproc, 32)` once, keeps a value you set, and adds it on
`upgrade` when missing; without it compose falls back to 8.

The home layout has the same knob: the combined `api` container reads `API_WORKERS` and its Python API member
(`docker/app/s6-rc.d/api-py/run`) exports it as `WEB_CONCURRENCY`; the installer proposes `min(nproc, 8)` there. A
`WEB_CONCURRENCY` line of your own in `.env` is ignored on both layouts. `./openprocessor config workers` shows the
value and `./openprocessor config workers N` sets it and prints the `restart` that applies it.

Each process takes an equal share of three deployment totals, so more workers do not mean more connections:

| Total | Per process |
|---|---|
| `OP_DB_API_CONNECTIONS_TOTAL` (128) | `max(1, total // (API_WORKERS * OP_API_REPLICAS))` database connections |
| 2048 executor threads | `max(4, 2048 // API_WORKERS)` threads (64 at 32 workers) |
| 128 frame engine gRPC channels, 2048 in-flight calls | `max(1, 128 // API_WORKERS)` channels, `max(8, 2048 // API_WORKERS)` in flight (4 and 64 at 32 workers) |

With several replicas set `API_WORKERS=1` and raise `OP_API_REPLICAS`: jobs, events and claims live in PostgreSQL and
Valkey, so a replica needs nothing else. The uvicorn `--limit-concurrency=512` stays a per-process limit.

### Curation quick-config

`env.template` has a "Curation quick-config" block with every key the
curation tiers need: the ingest detector (`OP_INGEST_PRIMARY_*`), the
segmenter and VLM endpoints, the feature flags and the GPU keys. Projects,
prompt packs, region profiles, keymaps and the active VLM are not `.env`
settings: they are created and activated through the API. The installer writes exactly that block; the detector keeps
its full class vocabulary (leave the class-id filter unset). `./openprocessor sample
coco` fetches the public, license-filtered COCO sample (200 images; `--full`
for 800) into `data/samples/`. Details: [docs/CURATION.md](docs/CURATION.md).

#### Where your images live (the source root)

The API and the workers read images from one source root, mounted read-only at `/data/source`; its host side is
`OP_SOURCE_ROOT_HOST` (the installer writes `./data`, or the folder you pass as `--source-root`; a re-run keeps it). Which services mount it, how to change it and the
aliases are in [Basic configuration](docs-site/docs/configuration/basic.mdx). Second roots need your own
`docker-compose.local.yml` (next).

### More than one source root and your own compose overrides

Photos on a second drive or a share are extra source roots. List each once, as `alias=/host/folder`, in
`OP_SOURCE_EXTRA_ROOTS` (or give the installer `--extra-source-root ALIAS=DIR`, repeated for each folder):

```bash
# .env
OP_SOURCE_EXTRA_ROOTS=archive=/srv/nas/archive,nightly=/srv/nas/nightly
```

The installer and `./openprocessor start` read that one list and write `docker-compose.source-roots.yml`, which
mounts every root read-only into every service that reads sources, so none can be missed: each service that
mounts the photo source folder (the Python services and workers, the video engine) gets `/data/<alias>` and
`OP_SOURCE_PATH_ALIASES=archive=/data/archive,nightly=/data/nightly`; the front (`api`) and the frame engine get
`/data/keys/<alias>`; the video engines also get the roots in `VE_MEDIA_ROOTS`. The file is rewritten at each
start, so a root added to `.env` reaches every service at the next `./openprocessor start`. Do not set
`OP_SOURCE_PATH_ALIASES` yourself in that case: both set is refused. A folder that is not mounted yet is made
empty by Docker, so check the path.

An install that listed the roots by hand (`OP_SOURCE_PATH_ALIASES` plus a mount per service in
`docker-compose.local.yml`) moves to the list: put each root in `OP_SOURCE_EXTRA_ROOTS`, delete
`OP_SOURCE_PATH_ALIASES` and those mounts, and start again.

`./openprocessor` and `make` also load `docker-compose.local.yml` (next to `docker-compose.yml`, ignored by git)
after the stock files, when it exists. Put anything else of your own in it: a changed `shm_size`, a mounted
credentials file. A file named `docker-compose.override.yml` is not read.

The upload store is the named volume `openprocessor-store` at `/data/store` (the landing folder is
`/data/store/landing`, inside it). Mounting `project_state` from the state volume needs Docker
Engine 26 or newer with a current Compose v2 (`volume.subpath`; the stack was checked with Compose 5.7). With `OP_DATA_DIR` set, the store is
the folder `${OP_DATA_DIR}/store`, which must be owned by uid 1000 (the front and the engine run as it); the installer (`--data-dir`) and `./openprocessor start` create it that way.

A service of your own may also join a network another project owns, declared `external: true`
in `docker-compose.local.yml` (for example the network of an S3 test bucket in a second project). The
installer's compose check lists only the networks this stack creates, and still requires exactly one,
`<project>_op_net`.

Then `./openprocessor start` (or `make up`) recreates the services. Check the merged result with
`docker compose -p <project> -f docker-compose.yml -f docker-compose.local.yml config`.

### The `openprocessor` CLI

Every install directory has an `openprocessor` script; a source checkout has
the same script at the repo root, with `scripts/openprocessor.sh` as a shim.
It runs every compose command with the right project name, `.env` and
project directory, and refuses to act on a compose project that another
directory created. Run `./openprocessor help` for the list.

| Command | What it does |
|---|---|
| `start` / `stop` | `docker compose up -d` / `down` for this install. `start` then waits until the frame engine's models are loaded and `/ready` answers 200, printing `models READY n of m` while it waits. The wait is bounded by `OP_READY_TIMEOUT` seconds (default 3600); when the models are still loading at the bound it says so and exits 2 (the services keep loading; `./openprocessor status` shows them), and a model that cannot load (missing file, failed load) exits 1 naming it |
| `restart [service]` | with a service: recreate it from the current compose files and `.env` (`up -d --force-recreate --no-deps <service>`), so a changed `.env` key or mount takes effect; its dependencies are left running. Without one: `docker compose restart` of every service, which keeps the old containers and does **not** apply configuration changes (use `start` for that) |
| `logs [service] [-f]` | last 100 lines of a service (50 of all), or follow with `-f` |
| `status` | containers, then API, frame engine and Grafana health on this install's ports, then GPU memory |
| `health` | print the API `/ready` JSON |
| `models [status]` / `models list` | prints the model repository index and each model's state against this release (`[CURRENT]`, `[STALE]`, `[MISSING]` with `models install --only GROUP`), read from `models/` so it prints when the frame engine is down |
| `models engines [--rebuild]` | build the TensorRT engines of every installed model the frame engine's settings need and that are missing or stale (all of them with `--rebuild`), check them (`op-frame-engine engines check`), restart the frame engine; refused with `OP_FRAME_ENGINE_EXECUTOR=rust` |
| `models install [--only GROUP]` / `models repair` | download each model from its publisher and convert it on your machine into the verified `model.safetensors` and `model.json` pair of the model groups (`preflight`, `base`, `yolo`, `mobileclip`, `faces`, `ocr`, `plate_detector`, `plate_text`, `pe`, `engines`; see [Plate model groups](#plate-model-groups)) into `models/`; skips the `faces` group when `OP_FACES_ENABLED=false` and groups that are up to date, and re-runs failed ones; `models repair` converts again what is missing or does not match its hash. Nothing is republished: each source file is the publisher's own, checked against a pinned SHA-256, kept in the model cache's `pytorch_models/` so a second run downloads nothing. Accepts `--yes` (never prompts; kept for scripted callers that pass it to every subcommand). With `--only GROUP` (and the executor `auto` or `tensorrt`) it builds that group's TensorRT engines after its weights, so the model is served at once; a full install builds them in the `engines` group. After the groups it runs `engines check`; a model whose engine is missing or stale fails the command and names the field |
| `engine-clients list\|add\|rotate\|remove\|check\|publish\|unpublish` | who may call the image engine, and its signed port on this computer ([Clients of the engine](#clients-of-the-engine)) |
| `network status` / `network lan [--address IPV4] [--url https://HOST[:PORT]] [--tls-cert FILE --tls-key FILE]` / `network local` | show where the web app is published, or switch it between every network interface and this computer only; writes `OP_CROPWRIGHT_BIND_ADDRESS`, `OP_PUBLIC_URL` and the certificate, recreates `cropwright`, `api` and `api-py`, never touches `OP_BIND_ADDRESS` (see [Use it from other computers on your network](#use-it-from-other-computers-on-your-network)) |
| `transcribe connect --url URL [--token-file PATH]` / `transcribe status` | connect your OpenTranscribe server: writes `OP_TRANSCRIBE_URL` (and `OP_TRANSCRIBE_TOKEN_FILE` with a token file, copied to `secrets/transcribe/token`, mode 600), recreates the services that read them; `status` shows the address and whether a token file is present, never the token (see [Transcripts from OpenTranscribe](docs/CURATION.md#transcripts-from-opentranscribe)) |
| `faces purge [--dry-run] [--yes]` | report or delete every stored face record, person id and name; `--yes` requires `OP_FACES_ENABLED=false` first (see [SECURITY.md](SECURITY.md#privacy-face-data)) |
| `plate-text purge --project SLUG [--dry-run \| --yes]` | report or remove every stored reading of plate text of one project; `--yes` requires the library's own mode `off` and an active region profile that marks plate text; no deployment-wide setting is needed (see [SECURITY.md](SECURITY.md#privacy-plate-text)) |
| `user list [--state STATE]` | list people: email, name, role, state and last sign-in (the install owner shows as `(install owner)` while it has no email); runs in the API image, so the stack must be up |
| `user disable EMAIL` / `user enable EMAIL` | stop a person's way in (their sessions and keys end) or restore it; the whole email, any case; an unknown email exits 1 and says so; the install owner is refused |
| `user sessions-revoke EMAIL` | end every session of a person without disabling them |
| `user setup-link` / `user reset-link EMAIL` | print a one-time link (72 hours) to set a password: the install owner's first link comes only from `setup-link`; `reset-link` serves any active or waiting person, the owner included. The link is shown once |
| `user service-keys [--rotate] [--service NAME]` | make or rotate the API keys of the services that call the API (the detection worker and the VLM worker), in the API image, into `secrets/service_keys/<name>`; the installer makes the files empty first so Docker never creates a directory there, and runs this command once the stack is healthy (a live key is kept, so a re-run changes nothing; a worker whose key was made or replaced is restarted). Restart the service after you rotate its key |
| `ocr purge [--dry-run] [--yes]` | report or delete every line in the core text index (`visual_search_ocr`); curation projects keep their text in their own indexes, which project delete removes (see [SECURITY.md](SECURITY.md#stored-recognized-text)) |
| `places install [--force]` | fetch the GeoNames place names (`cities500`, `admin1CodesASCII`, `admin2Codes`, `countryInfo`, the country boundaries `shapes_all_low` and the alternate names `alternateNamesV2` from download.geonames.org, license CC BY 4.0, credited in [ATTRIBUTION.md](ATTRIBUTION.md)) and load them into the database, in the API image. The boundaries name the country of a photo that is far from every town (Antarctica, Greenland's ice, the outback). The alternate names of the first-level regions (English, no language given and the search languages; never a historic name or an abbreviation) and the few in `examples/place_aliases.json` let a typed "Algarve" or "Faro District" name the region; an install loaded before they were added gets them with `places install --force`, which also places the library again. A database that holds towns but no boundaries (an install from before they were added) counts as not loaded, so one `places install` without `--force` brings them in and places the library again. The installer runs it once after the stack is healthy; a data set that is already loaded is left alone unless `--force`. Without it no photo gets a place name: `GET {library}` serves `places_data_set` as `null` until a data set is loaded. On a host with no network the installer warns `places: not loaded` and finishes; run the command later from a host that has network access |
| `export <model>` / `download <model>` | export a model to its repository files / download weights. Targets include `all`, `essential`, `status`; `export` also takes `yolo`, `scrfd`, `arcface`, `clip-image`, `clip-text`, `ocr`; `download` also takes `ocr` |
| `curation [up\|down\|logs\|status]` | start, stop, follow or list the curation workers (`status` is the default) |
| `sample coco [--full]` | fetch the public COCO sample into `data/samples/` using the export image |
| `config show` | print the `footprint:`, `storage:` and `upload:` lines, then `.env` with every token, key, secret and password redacted |
| `config image SERVICE TAG\|IMAGE` | set the image of one service without touching the others: `TAG` keeps the repository the install uses, `IMAGE` is a whole reference. The service must be one of the install's compose services, and the image must exist in the local image store or in its registry, or nothing is written. It writes the service's `OP_*_IMAGE` key (never printing other values of `.env`) and prints the `restart` command that applies it. A key that several services read (`OP_API_IMAGE` is the Python API, its workers and the combined `api` container) moves them together, and the command says so. A digest-pinned key set by tag is no longer verified against `images.lock`, and the command says that too |
| `config workers [N]` | show or set `API_WORKERS`, the API's process count on both layouts (compose passes it to the Python API as `WEB_CONCURRENCY`; on the home layout the member's run script does). A `WEB_CONCURRENCY` line in `.env` changes nothing. Refused when `N` times `OP_API_REPLICAS` exceeds `OP_DB_API_CONNECTIONS_TOTAL`; warns above the footprint's proposed count. Prints the `restart` command that applies it |
| `footprint [show]` | the footprint of this install, its layout, the tiers that are off and the values in force |
| `layout [show]` / `layout set home\|scale [--wait] [--timeout SECONDS]` | show the layout, or change it: runs this install's installer with `--layout`, stops what the new layout does not run and starts the new set; no data moves (see [Layouts](#layouts-home-and-scale)) |
| `reload MEMBER` | home layout: restart one process of the `api` container (code edits only; a changed `.env` needs `restart`). Scale: restarts that service |
| `footprint set auto\|tiny\|small\|standard` | change the footprint: runs this install's installer with `--footprint` (it checks the host, rewrites the values and restarts the services; refused while a training, probe or bake-off run holds the GPUs) |
| `gpu plan` | print the GPU keys from `.install/managed.env` and `.env`, then where the PE image encoder runs and whether this host can honor it (see [Spreading the PE encoder over GPUs](#spreading-the-pe-encoder-over-gpus)) |
| `vlm ...` | local VLM catalog and switching, see [Choosing a VLM](#choosing-a-vlm) |
| `quarantine on\|off\|status` | switch the quarantine overlay (`deploy/compose/docker-compose.quarantine.yml`, [Quarantine](docs/CURATION.md#quarantine)): writes `OP_QUARANTINE_OVERLAY` in `.env`, runs `up -d` so only the services whose configuration changed are recreated, and prints whether `api` mounts the sources folder writable or read-only |
| `storage move --to s3://<bucket> [--storage-endpoint URL] [--storage-region REGION] [--storage-access-key-id-file PATH --storage-secret-key-file PATH] [--dry-run] [--yes]` | move the local file store into a bucket: stops the stack, copies every file, verifies each object by SHA-256, then writes the bucket settings to `.env` and starts the stack again; the old folder is kept ([Storage](docs-site/docs/operations/storage.mdx)) |
| `train-mode on\|off` | stop (and later restart) the local VLM, plus the segmenter when it shares the training GPU, around a training run |
| `upgrade [--version vX.Y.Z]`, `repair`, `uninstall [...]` | run this install's own `setup-openprocessor.sh` against this directory (installed directories only) |
| `update` | in a checkout: pull images and rebuild; in an install directory: same as `upgrade` |
| `profile [minimal\|small\|standard\|full] [gpu_id]` | show the model profile in `.env`, or switch to one: sets `GPU_PROFILE` and the frame engine's sizes in `.env` (checkout only; restart `frame-engine` after; see [GPU sizing](docs-site/docs/deployment/gpu-sizing.mdx#switching-profile-later)) |
| `test [quick\|full\|visual]` | smoke test, the GPU-tier core route tests (`tests/gpu/test_gpu_core_routes.py`; needs `OP_API`, `OP_API_KEY`, `OP_TEST_FACE_IMAGES`), or the visual renderer (`scripts/validation/render_visual_results.py`; needs `OP_API_KEY`) (checkout only; `full` and `visual` need `.venv`) |
| `clean [cache\|models\|exports\|all]` | remove caches, downloaded weights, or exported model files (asks first) |
| `setup [flags]` | run `scripts/setup.sh` (checkout only) |
| `version` | print the CLI version |

### Plate model groups

Two groups serve plate reading (see [`docs/OCR.md`](docs/OCR.md)):

- `plate_detector`: the plate detector, OpenProcessor's own YOLO26n trained on public Open Images
  photos (AGPL-3.0). It is not published, so a public install has no plate detector and plate finding stays off
  (the screens say so and the engine starts without it). To turn it on, put a one-class Ultralytics detector
  (a `.pt` or an ONNX export; the class name must match `models/plate_detector/labels.txt`) at
  `<model cache>/pytorch_models/plate_detector/plate_detector.pt` (or `.onnx`), then run
  `./openprocessor models install --only plate_detector`, and turn the plate detector on under Models (both plate
  models are off until then; an upgrade from 0.7.0 that holds a detector keeps them on). The file is converted on your machine like
  every other model and checked against its source on two public photos. Until then the group is reported
  `unavailable` and nothing fails. Intended use: reading plates in your own photos, not surveillance and not
  owner lookup.
- `plate_reader`: the plate reader (the line reader of fast-plate-ocr, code MIT, weights license not stated by
  the publisher, see [ATTRIBUTION.md](ATTRIBUTION.md)); it reads each plate cut next to PP-OCR, and a reading
  both agree on is marked confident. Part of the default install; without it PP-OCR reads alone and the screens
  say so.

`./openprocessor models install --only plate_detector` (or `--only plate_reader`) fetches one group.

### Choosing a VLM

Labeling and region verification call an OpenAI-compatible vision-language
model. A deployment has a **registry** of endpoints (the built-in `env`
endpoint from `OP_VLM_URL`, plus any you save through the API) and each project
**activates** one. A project calls no VLM until it does, so installing a VLM never
makes an ingest wait for it. Three ways to get a model:

1. **Local model from the catalog** (the `vlm` tier). The catalog is
   `examples/vlm/catalog.tsv`. The installer picks the best `tested` entry
   that fits the free VRAM on the VLM GPU, or you name one with
   `--vlm-model-id ID`.
2. **Remote endpoint** at install time: `--vlm-remote URL --vlm-model NAME
   [--vlm-key-file PATH]`. The key goes to `secrets/vlm/`, never `.env`. A URL
   outside private address space needs consent (`OP_ALLOW_EXTERNAL_VLM=1`
   unattended) because crops leave the host.
3. **Registered endpoint** through `POST /curation/vlm/endpoints`, activated per
   project with `POST /curation/projects/{project}/vlm/endpoints/{name}/activate`.

Host-side commands for the local model:

| Command | What it does |
|---|---|
| `./openprocessor vlm list` | catalog entries with license, VRAM and status |
| `./openprocessor vlm status` | the model in `.env`, the endpoint, the model actually serving (probed) and the one requested through the API |
| `./openprocessor vlm use <id> [--force] [--yes]` | switch the local model: checks the GPU has room (`--force` to try anyway), checks a gated model's HuggingFace token, refuses while a training run holds the GPUs, pauses the workers, rewrites the VLM keys in `.env` (backup restored on failure), recreates the container, waits until it serves the model, probes it, then unpauses |
| `./openprocessor vlm apply [--force] [--yes]` | apply the model requested through `POST /curation/vlm/local/select` (does the same as `use`) |
| `./openprocessor vlm probe` | probe the in-compose endpoint and record what it serves |
| `./openprocessor vlm key set <slug>` | read a key from the terminal (hidden) into `secrets/vlm/<slug>`, mode 600; reference it from an endpoint as `secret:<slug>` |

Entries whose status is not `tested` are never picked automatically; `use`
accepts them with a warning. The API never restarts the container: it records
the wanted model and reports `restart_required`.

`use`, `apply` and `probe` need `OP_LOCAL_VLM_ENDPOINT` in `.env` (the installer
sets it to `env` with the `vlm` tier). To add the in-compose VLM to an install
that was made without it, re-run `./setup-openprocessor.sh --tiers <your
tiers>,vlm`, or set `OP_LOCAL_VLM_ENDPOINT=env` in `.env`, keep `vlm` in
`COMPOSE_PROFILES` and run `docker compose --profile vlm up -d vlm`.

### Offline installs from a local bundle

`scripts/release/build_deploy_bundle.sh vX.Y.Z [SRC] [OUT]` builds the release
assets locally; `--release-dir OUT --version vX.Y.Z` installs from them (still
checksum-verified). Images still come from a registry
unless they are already present locally (use `--image-tag` for local builds).
A later re-run, `repair` or `./openprocessor upgrade` of that install needs only
`--release-dir OUT`: the installed version is reused, and `--version` is for an
upgrade to another release.

### Spreading the PE encoder over GPUs

The PE image encoder is about 99 percent of the GPU work of `/ingest`, and one
card is bound by it (rates: [Measured performance](docs-site/docs/reference/performance.mdx)). A second (or third)
card runs a second (third) copy of the encoder: list the cards in
`FRAME_ENGINE_GPU_ID`.

```bash
# .env: the PE encoder on GPU 0 and GPU 2; everything else stays on GPU 0
FRAME_ENGINE_GPU_ID=0,2
API_GPU_ID=0
# or at install time
./setup-openprocessor.sh --gpu-plan engine=0+2,vlm=1
```

Rules, all enforced:

- The ids are host indexes from `nvidia-smi`. The frame engine sees the listed cards
  numbered in host order, so the **lowest id is the primary card**: the
  detector, face, MobileCLIP and OCR models stay there, and `API_GPU_ID` should
  name it. Every other listed card runs only the two encoders (the frame encoder and the crop encoder),
  one instance of each, about 1.5 GB for the frame encoder and 0.75 GB for the crop encoder, 1 GB with `PE_CROP_SIZE=336`.
- One frame engine, one batcher queue: whichever card is free takes the next
  batch, so a slower card simply takes fewer. The API and its clients are
  unchanged.
- All listed cards must share one compute capability. Cards of different models with the
  same capability (an RTX A6000 and an RTX 3080 Ti) work together.
- Fail closed. `./openprocessor gpu plan` exits 1 for an id the host does not
  have, a repeated id, mixed compute capabilities, or a card with less than the
  encoder's budget free; the installer refuses the same cases (`--force` only
  overrides the free-memory check) and a container asked for a missing device
  does not start. A card shared with the VLM or the segmenter is planned with the
  encoder's memory subtracted from theirs.
- `docker-compose.yml` passes `FRAME_ENGINE_GPU_ID` through unsplit (the NVIDIA runtime
  reads `0,2` as two devices), so no compose edit is needed.

Measured scaling is in [docs/PERFORMANCE.md](docs/PERFORMANCE.md#multi-gpu-pe-encoding-228).

### Video analysis

Videos are registered, played and trimmed by the default install. **Analyzing** them (what is in them, the
people, the words on screen, the moments you can search for) is done by the video engine, an optional
service that needs an NVIDIA card with a hardware video decoder (NVDEC). Until it runs, each video says
"Video analysis is not running on this server" and is not searched by what is in it.

The engine's image stands on NVIDIA's DeepStream container, whose license governs redistribution, so it is
built on your machine and never pulled or published. The installer does this for the `video` tier:

```bash
./setup-openprocessor.sh --tiers core,video --accept-deepstream-licence
```

The release bundle ships the engine's sources. The installer asks you to accept NVIDIA's license (type
`accept`; unattended runs need `--accept-deepstream-licence`, and without it the tier stays off with a message),
builds the image from NVIDIA's pinned DeepStream image (about 10 GB, a few minutes), exports the two detectors
(`./openprocessor models install --only video` does this step alone), writes `OP_VIDEO_ANALYSE=on` and
`OP_VIDEO_ENGINE_URLS` to `.env`, adds the `video` profile and places the engine on the media card
(`VIDEO_ENGINE_0_GPU_ID`, or `--gpu-plan video=N`). Your acceptance is recorded in
`.install/deepstream_licence_accepted`, so a re-run or an upgrade does not ask again.

The engine reads each video at the path the analysis worker reads it (and refuses any other). It gets every
source root from the same list as the workers, `OP_SOURCE_EXTRA_ROOTS` (see
[More than one source root](#more-than-one-source-root-and-your-own-compose-overrides)): each root is mounted
read-only and named in `VE_MEDIA_ROOTS`.

From a checkout you can also build and start it by hand:

```bash
make video-engine-image                                  # build it (from a checkout)
docker compose --profile video up -d video-engine-0      # one card (VIDEO_ENGINE_0_GPU_ID, default 0)
docker compose --profile video-second-gpu up -d video-engine-1   # a second card (default 2)
```

The first start builds the video engine's TensorRT engines (a few minutes); it is ready when `docker compose ps`
shows it healthy. The one-minute dispatch tick then queues every waiting video, newest first. `OP_VIDEO_ANALYSE=off`
registers videos and never analyses them (for a machine with no card), and `OP_VIDEO_ENGINE_URLS` lists the engines'
`host:port` addresses. More: [docker/video-engine/README.md](docker/video-engine/README.md).

---

See [The control plane](#the-control-plane-postgresql-valkey-and-the-workers) for running more
than one host.

## Install from source

For development, or to build the images yourself.

```bash
git clone https://github.com/davidamacey/OpenProcessor.git && cd OpenProcessor && ./scripts/setup.sh
```

When the pull of the published images fails, `setup.sh` builds from source. That first builds the local ffmpeg base image the root Dockerfile takes ffmpeg from (`scripts/release/build_ffmpeg_base.sh`, about two hours once, skipped when the image exists).

`setup.sh` flags (`./scripts/setup.sh --help` prints them):

| Flag | Meaning |
|---|---|
| `--yes`, `-y` | skip confirmation prompts and accept the defaults |
| `--profile=NAME` | force a GPU profile: `minimal`, `small`, `standard` or `full` (see [GPU profiles](docs-site/docs/deployment/gpu-sizing.mdx#gpu-profiles)) |
| `--gpu=ID` | use this GPU (default 0) |
| `--skip-models` | skip the model install step (models already in place) |
| `--skip-start` | do not start the services |
| `--force` | overwrite an existing `.env` (otherwise setup never touches one) |
| `--curation` | print the curation next steps at the end |

```bash
./scripts/setup.sh --yes                              # accept all defaults
./scripts/setup.sh --profile=standard --gpu=0 --yes   # choose profile and GPU
```

### What setup does

1. Checks Docker, Docker Compose, the NVIDIA driver and Docker's GPU runtime.
2. Detects your GPU and selects a profile from its free VRAM.
3. Creates the working directories.
4. Downloads the model weights from public sources (about 500 MB for all, about
   250 MB for the essential set). A failed download is a warning; export retries it.
5. Pulls the `api` and `frame-engine` images from Docker Hub. If the pull fails
   it builds them from the Dockerfiles instead.
6. Generates `.env` (the API worker count is sized
   from the CPU count, as for the installer; see [API worker count](#api-worker-count)).
7. Prepares the model files in `models/` (the `minimal` profile prepares the essential
   set only); they are kept on disk.
8. Starts the services and runs a smoke test.

### Working in a checkout

Manage the stack with `make` (`make up`, `make curation-up`, `make down`,
`make status`). The `./openprocessor` CLI (and its shim
`./scripts/openprocessor.sh`) uses the project `openprocessor` and warns when `.env` has no
`COMPOSE_PROJECT_NAME` line (the `.env` that `setup.sh` writes has none); set the line to
choose another name:

```bash
echo 'COMPOSE_PROJECT_NAME=openprocessor' >> .env
```

When you run `docker compose` by hand, pass `-p <project>` so you never act on
another stack that uses the default name.

The installer keeps what it computes from the host in `.install/managed.env`, next to the `.env` you edit. A bare
`docker compose` reads only `.env` to fill `${...}` in the compose files (image pins, worker counts, user ids), so
it would start the stack on defaults. Use `./openprocessor` where it has the command, or tell Compose to read both
files, `.env` last so your values win: `export COMPOSE_ENV_FILES=.install/managed.env,.env` in the shell you work
in (or `--env-file .install/managed.env --env-file .env` on each command). Compose reads the files in order and a
later file overrides an earlier one; `COMPOSE_ENV_FILES` is used when `--env-file` is not given, and it is read from
the shell, not from `.env`. See Docker's pages
[Set or change pre-defined environment variables](https://docs.docker.com/compose/how-tos/environment-variables/envvars/)
and [Interpolation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/).

### Manual installation

To run the steps yourself instead of `setup.sh`:

1. Clone the repository and create the directories:
   `mkdir -p logs cache/huggingface cache/pytorch_models outputs test_results`.
2. `./openprocessor download all` (or `essential`) fetches the publishers' pinned files; `models install` does it too.
3. `cp env.template .env` and edit it.
4. `./openprocessor start` (or `make up`): this starts the core stack, including the
   `frame-engine` container.
5. `./openprocessor models install` (`models status` checks it). Commands are in
   the [CLI table](#the-openprocessor-cli).
6. `./openprocessor start` again, then `make curation-up` if you want the curation workers.
7. Verify: `./openprocessor status`, `./openprocessor test quick`,
   `curl http://localhost:4603/ready`.

---

## Troubleshooting

Exit codes of the installer:

| Code | Meaning | What to do |
|---|---|---|
| 1 | general failure | read the last `[ERROR]` line and `.install/install.log` |
| 2 | usage | check the flags (`--help`); a port conflict you declined also exits 2: use `--port-base N` |
| 3 | project or container-name collision | another compose project already uses the name, or the dir is a checkout / another install: pass `--project NAME` or `--dir` |
| 4 | no usable GPU, or the GPU plan was refused | fix the driver / Container Toolkit, adjust `--gpu-plan`, or `--force` |
| 5 | Docker unreachable | start Docker; add your user to the `docker` group |
| 6 | HuggingFace token missing or rejected | for `segmenter`, accept the SAM 3 license on HuggingFace, then pass the token (`HF_TOKEN_FILE`) or `--reset-hf-token` |
| 7 | verification failed | a checksum, digest or `images.lock` check failed (including a lock line whose image repo does not match its key). Re-download; if it persists the release itself is inconsistent: report it |
| 8 | health check or model setup failed | `./openprocessor logs <service>`, fix, then `./setup-openprocessor.sh --repair` |
| 9 | consent not given, or data exist but a file that belongs to them is missing | re-run with `--yes`, or set the matching consent variable; for a missing file put it back (the message names it) |

Common cases:

- **"a container cannot see GPU N"**: the NVIDIA Container Toolkit is missing or
  not configured for Docker. On WSL2 this usually means GPU passthrough is off.
  The installer never falls back to CPU silently.
- **Port in use**: interactively the installer offers the next free port;
  unattended it takes it and warns. `--port-base N` moves the whole block.
- **No GPU**: there is no CPU inference path (every model runs on the GPU). The installer exits 4 and `--control-plane-only` is
  refused (removed in 0.7.0).
- **Failed model groups**: the summary lists them with
  `./openprocessor models install --only <group>` to retry each one.
- **Disk**: the installer warns if it cannot check free space; the images and the model files need tens of GB.
- **GPU out of memory ("CUDA out of memory", services crash)**: use a smaller
  profile (`--profile minimal` on the installer; in a checkout
  `./openprocessor profile minimal`, or `scripts/setup.sh --profile=minimal --force`).
  Or move other GPU services to another card: set `SEGMENTER_GPU_ID`,
  `VLM_GPU_ID` and `API_GPU_ID` in `.env`, run `./openprocessor gpu plan`, then
  `./openprocessor start`. `nvidia-smi` shows what else holds the GPU.
- **A model download or export fails**: stop other GPU processes, then `./openprocessor start` and
  `./openprocessor models repair`. Compare the driver (`nvidia-smi`) with the container's
  (`docker compose -p <project> exec frame-engine nvidia-smi`).
- **Photo ingest answers 503 `engine_unavailable`**: the frame engine (the service that
  decodes photos) is down, not ready or overloaded and nothing of the request was stored. Send it
  again after `Retry-After`; a bulk run does this itself. `./openprocessor status` and
  `./openprocessor logs frame-engine` show why:
  [The frame engine](docs-site/docs/operations/frame-engine.mdx).
- **A model shows as not ready**: `./openprocessor models status` shows which model files exist,
  `./openprocessor logs frame-engine` the reason, and `ls -la models/*/*/model.safetensors` confirms the files are there.
- **"Permission denied" from Docker**: `sudo usermod -aG docker $USER`, then log
  out and back in. `ls -la /var/run/docker.sock` shows the socket permissions.
- **Services will not start** (`docker compose up` fails): check port conflicts
  (`lsof -i :4603` for the API, `lsof -i :4613` for the frame engine metrics) and disk space
  (`df -h`). Run `./openprocessor start`, or `docker compose -p <project> up` without `-d` with `COMPOSE_ENV_FILES`
  set as described above, to see the output.

---

## Upgrade, repair, rollback, uninstall

Run these from the install directory:

```bash
./openprocessor upgrade [--version vX.Y.Z]
./setup-openprocessor.sh --repair
./setup-openprocessor.sh --rollback
./setup-openprocessor.sh --uninstall [--purge-volumes] [--purge-data] [--remove-images]
```

An install recorded as 0.6.x cannot move to 0.7.0 or later in place: the installer prints "this
version cannot upgrade in place; export your datasets and import them" and exits before it pulls,
backs up or stops anything. Export the datasets of the old install and import them into a new one.
A move between two 0.6.x releases and a re-run of the same version are not affected.

The restore point the upgrade takes is made by the `backup` command of the install being upgraded. Every
release that can upgrade in place (0.7.0 and later) has it. A release whose command line has no `backup` would
stop at that step before changing anything; no such release exists from 0.7.0, and the 0.6.x installs are the
export-and-import case above.

**Downgrade.** There is no downgrade of the schema. `--rollback` restores the newest backup of a
different version (release files and `.env`; it does not restore data). The upgrade itself
takes a restore point first (the install's own `backup now`, in its own images and without starting `db-migrate`, so it is the data before the migration; a postgres that is not running, also after `openprocessor stop`, is
started alone for it, with the install's own compose files and overlays such as `OP_DATA_DIR`, and put back as it was) and stops without changing anything when that fails. A later refusal (a failed image check, the GPU plan, a missing image) before the new version is started puts the release files, `.env` and `state.json` back from the backup it took first, so the install stays on the version it had; the message says so, and `--rollback` does the same by hand. An install with no backup place
gets a warning and no restore point (run `./openprocessor backup init`).

If the upgrade stops at "the settings import stopped", the database is already migrated, so `--rollback` is the wrong
way back. The message names the value to fix, in `.install/settings-import.env` (or in `.env`, where a name put
back is moved again by the next run); fix it and run the same command again, which imports and goes on.

An upgrade also fetches every model file that no longer matches the release, with the same code as `models install`, before it checks
health. If a fetch fails, the upgrade still completes: the engine keeps serving the old
files, the summary ends with `STALE model groups` and the command `./openprocessor models repair --only
<group>`, and `./openprocessor models status` lists the model as `[STALE]` until it is fetched. From 0.7.0
there are no old files the engine can read (0.7.0 kept TensorRT engines), so a group that fails is not served
until it is fetched: the upgrade from 0.7.0 needs internet access. What else the move from 0.7.0 carries, and the
few steps it leaves to you, are in [`docs/releases/upgrade_0.7.0_to_0.8.0.md`](docs/releases/upgrade_0.7.0_to_0.8.0.md).

What each step does, the backups it makes, the 0.6.x image-split note and the data backup are in
[Upgrade, repair and back up](docs-site/docs/operations/upgrade-and-backup.mdx). The flags are in the
[table above](#installer-flags).

### Moving an install directory

An install remembers the directory it was made in (`.install/state.json`), and the installer and the CLI refuse a
directory that records another one. After you move it (`mv`, `rsync`, a new disk), stop the stack where it ran,
move the install directory (and the `OP_DATA_DIR` folder with it when it lives inside), then adopt it at the new place:

```bash
./openprocessor stop                                    # before the move, from the old place
./setup-openprocessor.sh --dir /new/place --adopt-moved-install --dry-run   # the plan; changes nothing
./setup-openprocessor.sh --dir /new/place --adopt-moved-install
cd /new/place && ./openprocessor start
```

Adopting checks everything before it changes anything, and stops with "nothing was changed" when anything is
unclear: the old directory must no longer hold an install (a copy is refused), no container of the project may run
or belong to a third directory, every line of `.env`, `.install/managed.env` and the generated overlays that names the
old path must name it at a path boundary (`/old/data` is rewritten, `/old2/data` is refused by key), your own
`docker-compose.local.yml` must not name it (you edit it), and, with `OP_DATA_DIR`, the data folder must exist at
the new place. It then saves the originals under `.install/moved-from-<time>/`, removes the project's stopped
containers (they carry the old working directory; no data is in them), re-creates the bind store volume whose folder
moved (Docker keeps the folder a bind volume was made with; the data is the folder and is not touched), rewrites the
files and writes the new directory into `state.json` last, so an interrupted adopt can simply be run again.

### From a checkout

```bash
git pull
./openprocessor update      # pull images and rebuild
make up                     # recreate the services whose configuration changed
make curation-up            # same, for the curation workers
make dev-restart            # reload the source in api and the workers
```

The processes import their source once at start, so restart them after every
pull. `make rebuild` rebuilds the containers without cache. After major updates
you may need to fetch the model files again (`./openprocessor models repair`, then
`./openprocessor restart`).

To remove a checkout's stack:

```bash
./openprocessor stop                             # keeps volumes
docker compose -p openprocessor down -v          # -v removes volumes
docker compose -p openprocessor down --rmi all   # also remove the images
```

Use your own project name in place of `openprocessor` if you set
`COMPOSE_PROJECT_NAME`. Without `-p`, `docker compose` picks the project from
`.env` or the directory name, which may be a different stack. To clean up files:

```bash
rm -rf cache/pytorch_models/*.pt cache/pytorch_models/*.onnx
rm -rf models/*/*/model.safetensors
rm -rf .env docker-compose.local.yml
rm -rf cache/ logs/ outputs/ test_results/
```

---

## Scripts and your API key

The command-line scripts that call the API (the library importers, the upload and bulk-ingest tools, the labeled-dataset
import, the validation loaders and the evaluation kits) send your API key as `Authorization: Bearer`. Set it once in the
shell, `export OP_API_KEY=<your key>` (or pass `--api-key`, which shows in the process list). A script without a key stops and
names both ways. `./openprocessor vlm` reads `OP_API_KEY` too (an administrator's key; it never goes in a command line). A plain `http://` address that is not this machine is refused unless you pass `--allow-insecure-http`.

---

## Getting Help

- **Documentation:** See [README.md](README.md) and [CLAUDE.md](CLAUDE.md)
- **Building and scanning release images:** see [CONTRIBUTING.md](CONTRIBUTING.md#building-and-scanning-images)
- **Issues:** Report bugs at [GitHub Issues](https://github.com/davidamacey/OpenProcessor/issues)
