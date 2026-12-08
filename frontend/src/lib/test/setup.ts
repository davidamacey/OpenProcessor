/**
 * Global vitest setup. Selects a test project before any test runs —
 * `scoped()` throws `ProjectNotSelectedError` and `projectHref()` refuses
 * to build a link until a project is active (normally the `/p/[project]`
 * layout's `projectsStore.select()`). The test project's `prefix` is
 * `API_PREFIX` itself, so every existing scoped-call test keeps asserting
 * against `API_PREFIX` literals unchanged, and its slug is `default`, so
 * project links read `/p/default/...`. A test that exercises project
 * switching drives `projectsStore`/`setScopedPrefix()` itself.
 */
import { API_PREFIX } from '$lib/api';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from './fixtures/projects';

projectsStore.select(
  testProject({ slug: 'default', prefix: API_PREFIX, is_default: true }),
);

// jsdom has no IntersectionObserver. A list's foot (`InfiniteFooter`) observes its sentinel, so an
// inert default keeps every list test mounting; a test that drives the sentinel stubs its own.
class InertIntersectionObserver {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
  takeRecords(): IntersectionObserverEntry[] {
    return [];
  }
}
globalThis.IntersectionObserver ??=
  InertIntersectionObserver as unknown as typeof IntersectionObserver;

// Nor does it have ResizeObserver, which a virtual list (`VirtualList`) and `bind:clientWidth`
// read. An inert default keeps every list test mounting; a test that needs a laid-out list
// (`laidOut()` in `$lib/test/layout`) stubs its own.
class InertResizeObserver {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
globalThis.ResizeObserver ??= InertResizeObserver as unknown as typeof ResizeObserver;
