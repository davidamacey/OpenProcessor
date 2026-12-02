/**
 * The one place the QR library (`qrcode`, MIT) is imported: the text becomes a module matrix at
 * error-correction level M, drawn by `qrPath.ts`. Docs: https://github.com/soldair/node-qrcode
 * (`create(text, options)` returns the symbol with `modules.size` and `modules.data`).
 */
import { create } from 'qrcode';
import { modulesPath } from '$lib/library/qrPath';

export interface QrDrawing {
  /** Modules along one side. */
  size: number;
  /** SVG path data, one unit per module. */
  path: string;
}

export function qrDrawing(text: string): QrDrawing {
  const { modules } = create(text, { errorCorrectionLevel: 'M' });
  return { size: modules.size, path: modulesPath(modules.size, modules.data) };
}
