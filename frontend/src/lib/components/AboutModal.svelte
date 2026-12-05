<script lang="ts">
  import AboutBuild from '$components/about/AboutBuild.svelte';
  import AboutLegal from '$components/about/AboutLegal.svelte';
  import AppLogo from '$components/AppLogo.svelte';
  import Modal from '$components/Modal.svelte';

  interface Props {
    open: boolean;
    onclose: () => void;
    appName: string;
  }

  let { open, onclose, appName }: Props = $props();
</script>

{#if open}
  <Modal
    label="About {appName}"
    {onclose}
    panelClass="w-full max-w-lg rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  >
    <div class="mb-3 flex items-center gap-2">
      <AppLogo class="h-8 w-8 shrink-0 rounded border border-line-strong" />
      <h3 class="text-title font-semibold">{appName}</h3>
    </div>

    <p class="mb-3 text-body text-fg-2">
      {appName} is the web app of OpenProcessor. It has two parts, and you move between them
      with the switch at the top of the page.
    </p>
    <div class="mb-3 grid gap-2 sm:grid-cols-2">
      <div class="rounded-md border border-line p-3" data-testid="about-library">
        <p class="mb-1 text-body font-medium text-fg-1">Library</p>
        <p class="text-meta text-fg-2">
          Your own photos and videos: a timeline, people, places, memories, search,
          sharing, prints and backup.
        </p>
      </div>
      <div class="rounded-md border border-line p-3" data-testid="about-workspace">
        <p class="mb-1 text-body font-medium text-fg-1">Projects workspace</p>
        <p class="text-meta text-fg-2">
          Build a model from your own images: bring in crops, cluster them, label and
          review them, then train and promote a detector.
        </p>
      </div>
    </div>

    <div class="mb-4 rounded-md border border-line bg-surface-1/50 p-3">
      <p class="mb-2 text-meta font-medium text-fg-2">The Projects workspace cycle</p>
      <svg
        viewBox="0 0 400 210"
        class="w-full"
        role="img"
        aria-label="Dataset lifecycle: ingest, cluster, label and sort, train, evaluate and promote, looping back to ingest"
      >
        <defs>
          <marker
            id="about-arrow"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M0 0 L10 5 L0 10 z" fill="#71717a" />
          </marker>
        </defs>

        <!-- top row: Ingest -> Cluster -> Label & Sort -->
        <g font-family="inherit">
          <rect
            x="8"
            y="20"
            width="88"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#3f3f46"
          />
          <text x="52" y="45" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Ingest
          </text>

          <line
            x1="96"
            y1="40"
            x2="150"
            y2="40"
            stroke="#71717a"
            stroke-width="1.5"
            marker-end="url(#about-arrow)"
          />

          <rect
            x="152"
            y="20"
            width="96"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#3f3f46"
          />
          <text x="200" y="45" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Cluster
          </text>

          <line
            x1="248"
            y1="40"
            x2="302"
            y2="40"
            stroke="#71717a"
            stroke-width="1.5"
            marker-end="url(#about-arrow)"
          />

          <rect
            x="304"
            y="20"
            width="90"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#60a5fa"
          />
          <text x="349" y="40" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Label
          </text>
          <text x="349" y="53" text-anchor="middle" font-size="12" fill="#e4e4e7">
            &amp; Sort
          </text>

          <!-- down from Label & Sort to Train -->
          <line
            x1="349"
            y1="60"
            x2="349"
            y2="120"
            stroke="#71717a"
            stroke-width="1.5"
            marker-end="url(#about-arrow)"
          />

          <!-- bottom row: Promote/Best model <- Evaluate <- Train -->
          <rect
            x="304"
            y="122"
            width="90"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#f59e0b"
          />
          <text x="349" y="147" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Train
          </text>

          <line
            x1="304"
            y1="142"
            x2="250"
            y2="142"
            stroke="#71717a"
            stroke-width="1.5"
            marker-end="url(#about-arrow)"
          />

          <rect
            x="152"
            y="122"
            width="96"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#3f3f46"
          />
          <text x="200" y="147" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Evaluate
          </text>

          <line
            x1="150"
            y1="142"
            x2="96"
            y2="142"
            stroke="#71717a"
            stroke-width="1.5"
            marker-end="url(#about-arrow)"
          />

          <rect
            x="8"
            y="122"
            width="88"
            height="40"
            rx="7"
            fill="#18181b"
            stroke="#34d399"
          />
          <text x="52" y="140" text-anchor="middle" font-size="12" fill="#e4e4e7">
            Promote
          </text>
          <text x="52" y="153" text-anchor="middle" font-size="11" fill="#a1a1aa">
            best model
          </text>

          <!-- loop back up to Ingest, routed left of the diagram -->
          <path
            d="M 40 122 L 40 100 Q 40 90 30 90 L 20 90 Q 10 90 10 80 L 10 60"
            fill="none"
            stroke="#71717a"
            stroke-width="1.5"
            stroke-dasharray="3 3"
            marker-end="url(#about-arrow)"
          />
          <text x="200" y="188" text-anchor="middle" font-size="10.5" fill="#71717a">
            new model re-scores the dataset — disagreements feed the next label pass
          </text>
        </g>
      </svg>
    </div>

    <h4 class="mb-1 text-meta font-medium text-fg-2">What you are running</h4>
    <div class="mb-4"><AboutBuild {appName} /></div>

    <AboutLegal />

    <div class="flex justify-end">
      <button type="button" class="btn" onclick={onclose}>Close</button>
    </div>
  </Modal>
{/if}
