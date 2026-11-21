/**
 * What a photo that is several files shows: the words and icon of each member role, the member
 * that plays as the Live Photo motion, and the picture the viewer displays (the edited render
 * by default, the original on request). All of it comes from the served `files`; nothing here
 * guesses a bundle.
 */
import type { IconName } from '$components/ui/iconRegistry';
import type { PhotoDetail, PhotoFileWire } from '$contracts/ts/libraryWire';

interface RoleLook {
  label: string;
  icon: IconName;
  help: string;
}

const ROLES: Record<string, RoleLook> = {
  motion: {
    label: 'Live Photo motion',
    icon: 'live',
    help: 'The short clip recorded with the still. It plays when you hover or press the photo.',
  },
  edited: {
    label: 'Edited version',
    icon: 'edited',
    help: 'The edited render of this photo. The viewer shows it first; "Show original" switches.',
  },
  recipe: {
    label: 'Edit recipe',
    icon: 'metadata',
    help: 'The record of the edits made on the phone. It is kept; it is not a picture.',
  },
  raw: {
    label: 'RAW file',
    icon: 'raw',
    help: 'The camera raw file kept with the photo.',
  },
  sidecar: {
    label: 'Sidecar',
    icon: 'metadata',
    help: 'A metadata file kept beside the photo.',
  },
};

const FALLBACK: RoleLook = {
  label: 'Other file',
  icon: 'metadata',
  help: 'A file kept with this photo.',
};

export function roleLook(role: string): RoleLook {
  return ROLES[role] ?? FALLBACK;
}

function first(files: readonly PhotoFileWire[], role: string): PhotoFileWire | undefined {
  return files.find((f) => f.role === role);
}

export function motionFile(photo: Pick<PhotoDetail, 'files'>): PhotoFileWire | undefined {
  return first(photo.files, 'motion');
}

export function editedFile(photo: Pick<PhotoDetail, 'files'>): PhotoFileWire | undefined {
  return first(photo.files, 'edited');
}

/** The served path of the picture to show: the edited render unless the original is asked for. */
export function displayPath(
  photo: Pick<PhotoDetail, 'files' | 'preview_url'>,
  showOriginal: boolean,
): string {
  const edited = editedFile(photo);
  return edited && !showOriginal ? edited.path : photo.preview_url;
}

const BADGE_TITLES: Record<string, string> = {
  live: 'Live Photo: it has a short motion clip',
  edited: 'Edited: it has an edited version',
  raw: 'RAW: a camera raw file is kept with it',
};

/** What a tile badge means in words, or undefined for a badge this file does not know. */
export function badgeTitle(badge: string): string | undefined {
  return BADGE_TITLES[badge];
}
