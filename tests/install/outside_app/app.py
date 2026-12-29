"""An app of another project, written from the guide alone (docs-site/docs/guides/use-the-engine-from-another-app.mdx).

``app.py ADDRESS CLIENT SECRET_FILE PHOTO`` asks the image engine for everything a first app needs and prints one JSON
object. A refused sign-in is an answer too: ``{"refused": "UNAUTHENTICATED"}``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grpc
from openprocessor_vision import VisionClient, errors, pb


if TYPE_CHECKING:
    from collections.abc import Callable

#: A model that is not loaded yet answers MODEL_LOADING: a first start of the largest one takes minutes.
PATIENCE_S = 600.0
CALL_S = 120.0


def ask(method: Callable[..., Any], request: Any) -> Any:
    """One call, sent again for as long as the engine says that waiting helps, for the call or for an item of it."""
    until = time.monotonic() + PATIENCE_S
    while True:
        try:
            reply = method(request, timeout=CALL_S)
        except grpc.RpcError as error:
            wait = errors.retry_after(error)
            if wait is None or time.monotonic() + wait > until:
                raise
        else:
            waits = [s.retry_delay for s in statuses(reply) if s.HasField('retry_delay')]
            if not waits or time.monotonic() > until:
                return reply
            wait = max(w.seconds + w.nanos / 1e9 for w in waits)
        time.sleep(max(wait, 0.2))


def statuses(reply: Any) -> list[Any]:
    """The status of every item of a batch answer; a call with one answer has none."""
    if isinstance(reply, pb.TextResponse):
        return [page.status for page in reply.pages]
    if isinstance(reply, pb.ScoreResponse):
        return list(reply.image_status)
    if isinstance(reply, pb.AnalyzeResponse):
        return list(reply.outcomes)
    if isinstance(reply, pb.SegmentPromptResponse):
        return [result.status for result in reply.results]
    return []


def answers(vision: VisionClient, content: bytes) -> dict[str, Any]:
    stub = vision.stub
    photo = pb.ImageSource(content=content)
    known = ask(stub.Capabilities, pb.CapabilitiesRequest())
    found = ask(stub.Detect, pb.DetectRequest(image=photo))
    several = ask(
        stub.Analyze,
        pb.AnalyzeRequest(image=photo, detect=pb.DetectSpec(), embed_image=pb.EmbedImageSpec()),
    )
    faces = ask(stub.Faces, pb.FacesRequest(image=photo))
    text = ask(stub.Text, pb.TextRequest(images=[photo]))
    score = ask(stub.Score, pb.ScoreRequest(images=[photo], texts=['a photo', 'a spreadsheet']))
    first = max(found.result.detections, key=lambda d: d.score)
    centre = pb.Point(x=(first.box.x1 + first.box.x2) / 2, y=(first.box.y1 + first.box.y2) / 2)
    masks = ask(
        stub.SegmentPrompt,
        pb.SegmentPromptRequest(
            image=photo,
            want_masks=True,
            prompts=[pb.Prompt(text=first.class_name), pb.Prompt(include=[centre])],
        ),
    )
    not_ok = {
        type(reply).__name__: [s.reason for s in statuses(reply) if s.reason]
        for reply in (several, text, score, masks)
    }
    return {
        'caller': known.caller.name,
        'served': sorted(pb.Task.Name(task.task) for task in known.tasks if task.served),
        'size': [found.image.width_px, found.image.height_px],
        'not_ok': {name: reasons for name, reasons in not_ok.items() if reasons},
        'detected': [d.class_name for d in found.result.detections],
        'analyzed': [d.class_name for d in several.detect.detections],
        'vector': len(several.embed_image.vector.values),
        'faces': len(faces.result.faces),
        'similarities': list(score.similarities),
        # per prompt, per mask: whether its runs fill the picture exactly, and how much of the picture it covers
        'masks': [
            [
                [
                    sum(c.mask.runs) == c.mask.height_px * c.mask.width_px,
                    sum(c.mask.runs[1::2]) / (c.mask.height_px * c.mask.width_px),
                ]
                for c in result.candidates
            ]
            for result in masks.results
        ],
    }


def main() -> None:
    address, client, secret, photo = sys.argv[1:]
    with VisionClient(address, client, secret) as vision:
        try:
            said = answers(vision, Path(photo).read_bytes())
        except grpc.RpcError as error:
            if error.code() is not grpc.StatusCode.UNAUTHENTICATED:
                raise
            said = {'refused': error.code().name}
    print(json.dumps(said))


if __name__ == '__main__':
    main()
