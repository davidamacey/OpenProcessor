# openprocessor-vision

The Python client of the OpenProcessor image engine (gRPC contract `op.vision.v1beta1`). Send one
photo in, get boxes, faces, text lines or vectors out. The contract is a beta: its name becomes part
of every call path and changes once, to `v1`, when it is frozen.

It is not on PyPI. Install it from a checkout of this repository, or from a wheel file. Python 3.12
or newer.

```bash
pip install ./clients/python            # add [pages] to cut large pages: "./clients/python[pages]"
```

```bash
pip wheel ./clients/python --no-deps -w dist    # or build the wheel once
pip install dist/openprocessor_vision-*.whl     # and install that file anywhere
```

The generated code needs `grpcio` 1.81 or newer and `protobuf` 6.33.5 or newer (6 or 7).

## What you need from the engine

| | |
|---|---|
| an address | `openprocessor-engine:8001` from a container on the engine's `engine_net` network; `127.0.0.1:4620` on the engine's host once the port is published; `HOST:4620` with `ca_file` from another machine |
| a client name | 1 to 64 of `a-z`, `0-9` and `-` |
| a secret file | a file holding your client's secret, one line, at least 32 characters |

The engine's operator adds your app in the install folder:

```bash
./openprocessor engine-clients add my-app
```

It makes the secret file, `secrets/engine/clients/my-app`, and prints how to connect; the running engine reads the
change with no restart. `--class interactive` lets the app ask for that queue class, `--mount source/...` lets it
name files the engine can read, `./openprocessor engine-clients publish` opens the port on the engine's host. Keep
the secret file at mode 600: the engine refuses a secret that other users of the host can read. The whole guide:
[Use the engine from another app](https://github.com/davidamacey/OpenProcessor/blob/main/docs-site/docs/guides/use-the-engine-from-another-app.mdx).

## First call

```python
from pathlib import Path

from openprocessor_vision import VisionClient, pb

with VisionClient('openprocessor-engine:8001', 'my-app', '/run/secrets/my_app') as vision:
    photo = pb.ImageSource(content=Path('photo.jpg').read_bytes())
    reply = vision.stub.Detect(pb.DetectRequest(image=photo))
    for found in reply.result.detections:
        print(found.class_name, found.score, found.box)
```

Coordinates run from 0.0 to 1.0 on the displayed photo. A picture is always an encoded file (JPEG,
PNG and the other formats `Capabilities` lists), never raw pixels. `vision.stub.Capabilities(
pb.CapabilitiesRequest())` says which methods this engine serves and why not the others.

`vision.stub` is the generated `VisionService` stub and `pb` holds its messages; the comments of
`vision.proto` are their documentation. The client adds the sign-in to every call, takes messages up
to 16 MiB and gives each call a deadline of 30 seconds (pass `timeout=` to a call for another).

`AsyncVisionClient` takes the same arguments for asyncio; make it inside the event loop.

## Queue class and TLS

```python
VisionClient(address, client, secret_file, queue_class='interactive', ca_file='engine.pem')
```

`queue_class` is `live`, `interactive`, `bulk` (the default) or `backfill`, and may not be above your
entry's `max_class`. Without `ca_file` the channel is plain text, and the client opens one only to
this host or to a name without a dot (a compose service).

## When a call is refused

```python
import time

import grpc
from openprocessor_vision import errors

try:
    reply = vision.stub.Detect(request)
except grpc.RpcError as error:
    wait = errors.retry_after(error)       # seconds, or None: do not send it again
    if wait is None:
        raise
    print(errors.reason_of(error))         # for example QUEUE_FULL or MODEL_LOADING
    time.sleep(wait)
```

The package retries nothing by itself. Decide on the reason and the status code, not on the message
text. In a batch answer (`Text`, `Score`, `Analyze`) each item or task carries its own reason and
`retry_delay`.

## Masks from a click or a word

```python
from openprocessor_vision.masks import mask_to_array, mask_to_coco

photo = pb.ImageSource(content=Path('photo.jpg').read_bytes())
click = pb.Prompt(include=[pb.Point(x=0.4, y=0.6)])
reply = vision.stub.SegmentPrompt(
    pb.SegmentPromptRequest(image=photo, prompts=[click, pb.Prompt(text='wheel')], want_masks=True)
)
for result in reply.results:                 # one per prompt, in order
    for found in result.candidates:          # none: the object is not there
        pixels = mask_to_array(found.mask)   # bool, [height, width]; needs the extra `masks`
        rle = mask_to_coco(found.mask)       # for pycocotools
```

No released engine serves `SegmentPrompt` yet: `Capabilities` says so (`TASK_NOT_BUILT`). The fake
engine does, so an app can be written against it now:

```bash
cargo run --release -p op_vision_fake -- --client my-app:/path/to/secret   # in engine/
```

Its masks are ellipses around the first include point, or inside the box, with a disc cut out at
each exclude point. `--prompt-boxes` makes it take a box in a prompt; without it a box is refused,
`PROMPT_NOT_SUPPORTED`. `Capabilities` states which, as `limits.max_prompt_boxes`.

## Large pages

The engine shrinks a page to 1920 pixels on its long side, so small print on a large page is lost.
With the `pages` extra:

```python
from PIL import Image
from openprocessor_vision import pages

with Image.open('page.png') as page:
    strips = pages.cut(page)
request = pb.TextRequest(images=[pb.ImageSource(content=strip.content) for strip in strips])
reply = vision.stub.Text(request)
for line in pages.join(strips, reply.pages):
    print(line.text, line.quad)            # page coordinates
```

A page is cut into strips over its full width, as high as the page is wide, that overlap by 192
pixels. A strip wider than 1920 pixels is still shrunk (an A4 page at 300 dots per inch by a quarter
instead of nearly a half); cut columns yourself if you need more. One call takes a limited number of
images (`Capabilities`, `max_text_images`), and all the strips of a call travel in one message of at most
16 MiB: send a very long page in several calls and join all their `pages` at once.

## For maintainers

`src/openprocessor_vision/_pb/` is generated by `scripts/codegen/vision_client_stubs.py` from the
contract crate's `vision.proto`; never edit it by hand. Tests: `tests/vision_client/`.
