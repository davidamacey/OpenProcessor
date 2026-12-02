/**
 * Words the Phones screens show that the server does not serve yet. `PhoneDevice` carries the
 * state words and the last error, but no sentence for the forget question or the connect help.
 * They are held here, and nowhere else, until the server serves them (owed: L-DV, see the
 * hand-back of lane F16).
 */
export const PHONE_WORDS = {
  forgetBody:
    'This library stops backing up this phone and its key is ended. The photos already backed up stay in the library. To back up again, connect the phone again.',
  connectHelp: 'Open the Cropwright app on your iPhone and scan this code',
  connectCopyHelp: 'Or type the address and library in the app',
} as const;
