/**
 * `vlmAvailability`: the "not yet deployed" gate for the
 * VLM endpoint registry. It serves no capability flag for its registry
 * routes, so this probes the GLOBAL `GET {prefix}/vlm/endpoints` once
 * (404/501 = every registry surface absent, no other `/vlm/*` request
 * fires). Unlike the project-scoped gates it is deployment-wide, so it is
 * NOT registered with the project-change resets. See `ConfigAvailability`.
 */
import { ConfigAvailability } from '$lib/config/configAvailability.svelte';
import { listVlmEndpoints } from '$lib/api_vlm';

export const vlmAvailability = new ConfigAvailability(() => listVlmEndpoints());
