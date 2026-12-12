/**
 * Served `VideoChoiceView`s for tests. `processingVideoServed.json` is the backend's own answer:
 * each view is built by `build_video_view` (`src/services/curation/processing_view_video.py`)
 * from `resolve_video_choice` over two installed detectors (the default `default_detector` and
 * `yolo11n`), so a test never invents a label, a preset or a sentence. Regenerate with `scripts/codegen/video_choice_fixture.py` when
 * a word, a preset or a rule of the backend changes.
 */
import type { VideoChoiceView } from '$contracts/ts/curationWire';
import served from './processingVideoServed.json';

type ServedName =
  'full' | 'find_in_videos' | 'faces_off_not_followed' | 'custom_detector_classes';

/** A deep copy of one served view, so a test may edit it. */
export function videoView(
  name: ServedName = 'full',
  over: Partial<VideoChoiceView> = {},
): VideoChoiceView {
  return { ...(structuredClone(served[name]) as VideoChoiceView), ...over };
}
