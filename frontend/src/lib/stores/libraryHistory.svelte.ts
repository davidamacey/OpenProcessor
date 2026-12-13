/**
 * Whether the library's History drawer is open. The drawer is mounted once by the library shell; the
 * toolbar of the shell, the photo viewer and the culling screen each open it from here.
 */
class LibraryHistory {
  open = $state(false);

  show(): void {
    this.open = true;
  }

  hide(): void {
    this.open = false;
  }
}

export const libraryHistory = new LibraryHistory();
