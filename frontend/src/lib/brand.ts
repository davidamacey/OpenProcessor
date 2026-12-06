/** The wordmark and badge: env-configurable so a rebrand or a white-label deployment needs no
 *  code change (the `PUBLIC_*` convention of `PUBLIC_TRITON_API_URL` in `$lib/api`). */
export const APP_NAME =
  (import.meta.env?.PUBLIC_APP_NAME as string | undefined) || 'Cropwright';
export const APP_BADGE =
  (import.meta.env?.PUBLIC_APP_BADGE as string | undefined) || 'CW';
