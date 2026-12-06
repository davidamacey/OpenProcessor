import type { CapabilityFeature, SystemCapabilities } from '$contracts/ts/libraryWire';

export function feature(patch: Partial<CapabilityFeature> = {}): CapabilityFeature {
  return {
    name: 'faces',
    label: 'Faces',
    available: true,
    reason: null,
    words: 'Faces are found and grouped by person.',
    ...patch,
  };
}

/** A served document for the footprint `tiny`: training and the workspaces off. */
export function testCapabilities(
  patch: Partial<SystemCapabilities> = {},
): SystemCapabilities {
  return {
    footprint: 'tiny',
    tiers: ['core', 'cropwright'],
    gpu: {
      name: 'NVIDIA GeForce RTX 3050 Ti',
      memory_mib: 4096,
      compute_capability: '8.6',
      budget_mib: 3277,
    },
    features: [
      feature(),
      feature({
        name: 'training',
        label: 'Training',
        available: false,
        reason: 'tier_off',
        words:
          'Training is not installed: run the installer again with --tiers core,trainer,cropwright.',
      }),
      feature({
        name: 'workspaces',
        label: 'Workspaces',
        available: false,
        reason: 'tier_off',
        words: 'This install has the photo library only.',
      }),
    ],
    ...patch,
  };
}
