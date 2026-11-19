/**
 * Keeps the labels on a photo's boxes from covering each other. The labels are laid out by the
 * browser at the top-left of their boxes; this says how far to lift each one so that none touches
 * another. Presentation only: the label text is the served one.
 */

export interface LabelRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

const GAP = 2;

// A DOMRect's fields are getters on its prototype, so it cannot be spread: copy them by name.
function at(r: LabelRect, lift: number): LabelRect {
  return { left: r.left, top: r.top - lift, width: r.width, height: r.height };
}

function touches(a: LabelRect, b: LabelRect): boolean {
  return (
    a.left < b.left + b.width &&
    b.left < a.left + a.width &&
    a.top < b.top + b.height &&
    b.top < a.top + a.height
  );
}

/** For each label, in the order given, the distance in pixels to lift it so it overlaps none of
 *  the labels before it. The first label of a crowd stays put. */
export function stackOffsets(rects: LabelRect[]): number[] {
  const placed: LabelRect[] = [];
  return rects.map((r) => {
    let lift = 0;
    // Each pass either clears the label or lifts it past one more placed label, so n + 1 passes end it.
    for (let pass = 0; pass <= placed.length; pass++) {
      const moved = at(r, lift);
      const hit = placed.find((p) => touches(moved, p));
      if (!hit) break;
      lift = r.top + r.height - hit.top + GAP;
    }
    placed.push(at(r, lift));
    return lift;
  });
}

/** Lifts the given label elements so none covers another. Measures them in place (their own lift
 *  is cleared first), then sets `transform` on the ones that must move. */
export function liftOverlappingLabels(labels: HTMLElement[]): void {
  for (const l of labels) l.style.transform = '';
  const measured = labels
    .map((el) => ({ el, r: el.getBoundingClientRect() }))
    .sort((a, b) => a.r.left - b.r.left || a.r.top - b.r.top);
  const offsets = stackOffsets(measured.map(({ r }) => r));
  measured.forEach(({ el }, i) => {
    if (offsets[i] > 0) el.style.transform = `translateY(-${offsets[i]}px)`;
  });
}
