<script lang="ts">
  /**
   * A 360 photo (`panorama: 'equirectangular'`) as a sphere the person looks around in: drag or use
   * the arrow keys to turn, scroll or pinch to zoom. The picture is the photo's served preview.
   * The viewer is Photo Sphere Viewer (MIT), created when the component mounts and destroyed when it
   * goes; a picture that does not load is reported to the owner, which shows its own retry.
   */
  import { Viewer } from '@photo-sphere-viewer/core';
  import '@photo-sphere-viewer/core/index.css';

  interface Props {
    /** The equirectangular picture's address. */
    url: string;
    /** Called once when the picture could not be loaded as a sphere. */
    onerror: () => void;
    onload?: () => void;
  }
  let { url, onerror, onload }: Props = $props();

  let container: HTMLDivElement | undefined = $state();

  $effect(() => {
    if (!container) return;
    const viewer = new Viewer({
      container,
      panorama: url,
      navbar: ['zoom', 'move', 'fullscreen'],
      touchmoveTwoFingers: false,
      mousewheelCtrlKey: false,
    });
    viewer.addEventListener('ready', () => onload?.(), { once: true });
    viewer.addEventListener('panorama-error', () => onerror(), { once: true });
    return () => viewer.destroy();
  });
</script>

<div
  bind:this={container}
  class="size-full"
  role="img"
  aria-label="360 degree photo; drag to look around"
  data-testid="viewer-panorama"
></div>
