"""Run RV6: trackers, face path, detection interval and precision of the video engine (chapter 14).

Research script, ships no product code. It scores the per-frame dumps of the private DeepStream spike (the bundle
under ``artifacts_local/research_runs/RV6/``) against set V's judged people truth and COCO val.

Definitions fixed at registration (never changed after a score is seen):

* A *judged face box* is a DV14c proposal (SCRFD, path F, FP16, score at least 0.5, every judged frame of a set V
  clip with judged people) that the DV14c judges gave one of that frame's judged letters. A box the judges called
  ``none`` is a non-person and is a false positive when an arm reports it.
* An arm's *face boxes* at a judged frame are the faces of the dump frame nearest that time. Their track is the face's
  own track (path F) or its parent person's track (path P).
* A hypothesis box *takes the letter* of the judged face box it overlaps with IoU of at least 0.5 (best overlap);
  with none it is *unlettered* and stays out of purity.
* Purity: over all tracks, the lettered boxes that carry their track's majority letter, divided by all lettered
  boxes; the minimum over tracks is reported too.
* An *appearance* is a judged letter's span of a clip (``people_spans``) that holds at least one judged face box.
  It is *covered* when at least half of its judged frames with a judged face box have an arm box with IoU of at least
  0.5 to it. Tracks per appearance: the distinct arm tracks among the boxes covering it, averaged over covered
  appearances.
* Rank: purity bar first, then identity recall (IDR), then the detector cost, a count of frames inferred per second
  of media (never a timing).

Methods: CLEAR MOT (Bernardin and Stiefelhagen 2008, https://doi.org/10.1155/2008/246309) and identity measures
(Ristani et al. 2016, https://arxiv.org/abs/1609.01775) through ``motmetrics`` 1.4.0 as the private grader does
(``MOTAccumulator(auto_id=True)``, distance 1 - IoU, NaN below IoU 0.5, ``update()`` on every judged frame);
object recall by ``pycocotools`` 2.0.11 (https://github.com/cocodataset/cocoapi, ``COCOeval``).
"""

from __future__ import annotations

from typing import Final


#: The bars of the retired RV3 (face tracks) and of the rescope's section 7.2 for INT8, fixed at step 1, and the two
#: matching constants. The SCRFD graph of L-VM applies the photo engine's FACE_CONFIDENCE itself
#: (export/scrfd_end2end.py SCORE_MIN), so no box below 0.5 exists in any arm: the card's 0.3 for the DV14c proposals is
#: not reachable without a second export.
BARS: Final = {
    'purity': 0.99,
    'coverage': 0.90,
    'tracks_per_appearance_max': 2.0,
    'int8_recall_drop_max': 0.01,
    'int8_speedup_min': 1.2,
    'path_p_miss_max': 0.05,
    'iou_min': 0.5,
    'proposal_score_min': 0.5,
}
