/**
 * Puts WebVTT cues on the element's timeline.
 *
 * The storyboard and caption files are written on the stored (FFmpeg) timeline. When the element
 * counts a leading empty edit (`timelineShift`), its times are the stored ones plus the shift, so
 * each cue must move by the same amount. A cue's `startTime` and `endTime` are writable
 * (https://developer.mozilla.org/en-US/docs/Web/API/TextTrackCue; HTML Standard, "text track
 * cue"), and `TextTrack.cues` is null until the track is loaded and not disabled
 * (https://developer.mozilla.org/en-US/docs/Web/API/TextTrack/cues). The stored times are kept
 * per cue so a repeated call, or a changed shift, never adds the shift twice.
 */

type Timed = { startTime: number; endTime: number };

export class CueShifter {
  private readonly stored = new WeakMap<object, [number, number]>();

  /** Sets every loaded cue of `tracks` to its stored time plus `shift`. */
  apply(tracks: TextTrackList, shift: number): void {
    for (let i = 0; i < tracks.length; i += 1) {
      const cues = tracks[i].cues;
      if (!cues) continue;
      for (let j = 0; j < cues.length; j += 1) {
        const cue = cues[j] as unknown as Timed;
        let at = this.stored.get(cue);
        if (!at) {
          at = [cue.startTime, cue.endTime];
          this.stored.set(cue, at);
        }
        cue.startTime = at[0] + shift;
        cue.endTime = at[1] + shift;
      }
    }
  }
}
