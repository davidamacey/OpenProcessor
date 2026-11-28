<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  /**
   * The served loop as a stepper: every step in the order the backend gives. A done step is one
   * muted line; the first undone step is the open one, with its detail and the page's one primary
   * button (or the served action's button); the rest are one line each. Label, detail, done flag
   * and the page each link opens all come from `GET /next_steps`; nothing is derived here.
   */
  import { resolve } from '$app/paths';
  import { projectHref, type ProjectSubPath } from '$lib/projectPaths';
  import type { WorkflowStep } from '$lib/types_workflow';

  let {
    steps,
    next,
    slug,
    onaction,
  }: {
    steps: readonly WorkflowStep[];
    next: WorkflowStep | null;
    slug: string;
    /** A step's served `action` (a write instead of a page): the page opens its dialog. */
    onaction?: (step: WorkflowStep) => void;
  } = $props();

  /** The button's words: the step's served label (`Create classes from the detector`). */
  const actionLabel = (step: WorkflowStep): string => step.label;

  function path(step: WorkflowStep): ProjectSubPath {
    return `/${step.section}${step.query ? `?${step.query}` : ''}` as ProjectSubPath;
  }
</script>

<section class="surface p-4" data-testid="next-steps" aria-labelledby="next-steps-title">
  <h2 id="next-steps-title" class="mb-3 text-title font-semibold">Next steps</h2>
  <ol class="flex flex-col gap-2">
    {#each steps as step (step.id)}
      {@const current = next?.id === step.id}
      <li
        class="flex items-start gap-x-3 text-body {current
          ? 'rounded-control border border-line-strong bg-surface-2 px-3 py-2'
          : ''}"
        data-testid="next-step"
        data-step-id={step.id}
        data-done={step.done}
      >
        <Icon
          name={step.done ? 'circle-check' : 'circle'}
          size={14}
          label={step.done ? 'Done' : 'To do'}
          class="mt-1.5 shrink-0 {step.done ? 'text-success-text' : 'text-fg-3'}"
        />
        <div
          class="flex min-w-0 flex-1 flex-col items-start gap-1 sm:flex-row sm:flex-wrap sm:items-center sm:gap-x-3"
        >
          {#if current && !step.action}
            <a
              href={resolve(projectHref(path(step), slug))}
              class="btn btn-primary btn-sm"
              aria-current="step"
              data-testid="next-step-current">{step.label}</a
            >
          {:else}
            <a
              href={resolve(projectHref(path(step), slug))}
              class="inline-flex min-h-6 items-center font-medium {step.done
                ? 'text-fg-3'
                : 'text-fg-1'}"
              aria-current={current ? 'step' : undefined}
              data-testid={current ? 'next-step-current' : undefined}>{step.label}</a
            >
          {/if}
          {#if !step.done}
            <span class="text-fg-2">{step.detail}</span>
          {/if}
          {#if step.action && !step.done && onaction}
            <Button
              size="sm"
              variant={current ? 'primary' : 'secondary'}
              onclick={() => onaction(step)}
              data-testid="next-step-action">{actionLabel(step)}</Button
            >
          {/if}
        </div>
      </li>
    {/each}
  </ol>
</section>
