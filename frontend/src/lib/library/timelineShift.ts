/**
 * Where a video element's timeline starts, against the times the server serves.
 *
 * Every time the API stores or serves counts from the file's presentation start (FFmpeg's
 * `start_time`: the earliest start of its audio and video streams). The original file may open with
 * an empty edit (ISO/IEC 14496-12 section 8.6.6, an `elst` entry with `media_time` -1), and a
 * browser that plays the container's own timeline counts that empty part: its `currentTime` for a
 * frame is the stored time plus the start, and its `duration` includes the start too. A browser that
 * rebases to the first frame, and every copy the server writes (the remux, the HLS stream), counts
 * from the presentation start and needs no shift. The HTML Standard says `duration` is the length of
 * the resource on the media timeline (https://html.spec.whatwg.org/multipage/media.html#dom-media-duration),
 * so the element tells which of the two it is: its duration is the served one (the length of the
 * tracks on the container's timeline, start included) or the served one less the start.
 */

/**
 * Seconds to add to a served time before it is given to the element, and to take off a time read from
 * it. 0 unless the original file has a start the element's timeline counts.
 *
 * @param startOffsetS the served `start_offset_s`; null when the file's boxes were not read.
 * @param servedDurationS the served `duration_s`.
 * @param elementDurationS the element's `duration` after its metadata loaded (NaN or infinite for a
 *   stream whose end is not known yet, which is a copy and has no shift).
 */
export function timelineShift(
  startOffsetS: number | null,
  servedDurationS: number | null,
  elementDurationS: number,
): number {
  if (startOffsetS === null || !(startOffsetS > 0)) return 0;
  if (servedDurationS === null || !Number.isFinite(elementDurationS)) return 0;
  const countsStart =
    Math.abs(elementDurationS - servedDurationS) <
    Math.abs(elementDurationS - (servedDurationS - startOffsetS));
  return countsStart ? startOffsetS : 0;
}
