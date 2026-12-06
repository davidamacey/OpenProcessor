<script lang="ts">
  /**
   * Drawing a face the detector missed: the photo is covered by a layer where a drag draws the
   * box. The keyboard does the same without a pointer: the arrows move the box, Shift with the
   * arrows resizes it, Enter names the face and Escape stops. The box is in the photo's own
   * 0 to 1 coordinates, so it does not depend on the zoom. The same layer draws a plate the
   * detector missed: `subject` says what is being boxed, and its words and icon come with it.
   */
  import { on } from 'svelte/events';
  import Button from '$components/ui/Button.svelte';
  import {
    DEFAULT_BOX,
    KEY_STEP,
    boxFromPoints,
    moveBox,
    resizeBox,
    type Box,
    type Point,
  } from '$lib/components/library/viewer/drawBox';

  interface Subject {
    /** What the box goes round, in the layer's spoken name: "face", "plate". */
    noun: string;
    /** The button that finishes the box, and the spoken name of Enter: "Name this face". */
    confirm: string;
    icon: 'faces' | 'car';
  }
  interface Props {
    /** The box is final: ask who it is. */
    onconfirm: (box: Box) => void;
    oncancel: () => void;
    subject?: Subject;
  }
  const FACE: Subject = { noun: 'face', confirm: 'Name this face', icon: 'faces' };
  let { onconfirm, oncancel, subject = FACE }: Props = $props();

  let box = $state<Box>([...DEFAULT_BOX]);
  let layer = $state<HTMLElement | null>(null);
  let from = $state<Point | null>(null);

  const at = (e: PointerEvent): Point => {
    const r = layer!.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
  };

  function down(e: PointerEvent): void {
    if (e.button !== 0) return;
    layer!.setPointerCapture(e.pointerId);
    from = at(e);
  }

  function move(e: PointerEvent): void {
    if (!from) return;
    const drawn = boxFromPoints(from, at(e));
    if (drawn) box = drawn;
  }

  function up(): void {
    from = null;
  }

  const ARROWS: Record<string, [number, number]> = {
    ArrowLeft: [-KEY_STEP, 0],
    ArrowRight: [KEY_STEP, 0],
    ArrowUp: [0, -KEY_STEP],
    ArrowDown: [0, KEY_STEP],
  };

  function onkeydown(e: KeyboardEvent): void {
    const arrow = ARROWS[e.key];
    if (arrow) box = e.shiftKey ? resizeBox(box, ...arrow) : moveBox(box, ...arrow);
    else if (e.key === 'Enter') onconfirm(box);
    else if (e.key === 'Escape') oncancel();
    else return;
    e.preventDefault();
    e.stopPropagation();
  }

  // Svelte delegates `onkeydown` to the root, after the dialog around the viewer has seen the
  // key: Escape would close the viewer. `on` attaches the handler to the element itself.
  function keys(node: HTMLElement) {
    node.focus();
    return { destroy: on(node, 'keydown', onkeydown) };
  }
</script>

<!-- The layer is a keyboard widget of its own (arrows, Enter, Escape): it takes focus. -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div
  bind:this={layer}
  class="absolute inset-0 cursor-crosshair touch-none focus-visible:outline-2 focus-visible:outline-accent"
  role="application"
  aria-label="Draw a box round the {subject.noun}. Arrow keys move it, Shift with the arrows resizes it, Enter finishes it ({subject.confirm}), Escape stops."
  tabindex="0"
  data-testid="draw-face"
  use:keys
  onpointerdown={down}
  onpointermove={move}
  onpointerup={up}
  onpointercancel={up}
>
  <div
    class="pointer-events-none absolute rounded-chip border-2 border-accent bg-accent-soft"
    style:left="{box[0] * 100}%"
    style:top="{box[1] * 100}%"
    style:width="{(box[2] - box[0]) * 100}%"
    style:height="{(box[3] - box[1]) * 100}%"
    data-testid="draw-box"
  ></div>
  <div
    class="absolute inset-x-0 bottom-2 flex flex-wrap justify-center gap-2 px-2"
    onpointerdown={(e) => e.stopPropagation()}
    role="presentation"
  >
    <Button
      variant="primary"
      icon={subject.icon}
      class="touch:min-h-11"
      data-testid="draw-confirm"
      onclick={() => onconfirm(box)}
    >
      {subject.confirm}
    </Button>
    <Button class="touch:min-h-11" data-testid="draw-cancel" onclick={oncancel}>
      Cancel
    </Button>
  </div>
</div>
