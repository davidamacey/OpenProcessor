import type { DirectUploadRejected } from '$contracts/ts/curationWire';

/**
 * One sentence for each reason the finish route refuses a file (`DirectUploadRejected.error`), so
 * the Failed list never shows the bare code as its message. Typed as a full record: a code the
 * contract gains and this table lacks fails the type check.
 */
export const DIRECT_REJECTION_TEXT: Record<DirectUploadRejected['error'], string> = {
  not_found: 'The file did not reach the storage bucket, or its upload expired.',
  too_large: "The file is empty or larger than this deployment's upload limit.",
  bad_type: 'The file is not an accepted image type.',
  bad_parts:
    'The parts of this large file did not match what the bucket holds. Try it again.',
  failed: 'The storage bucket could not be read just now. Try the file again.',
};
