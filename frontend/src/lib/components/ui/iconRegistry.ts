/**
 * The icon set: Lucide (`@lucide/svelte`, ISC; ATTRIBUTION.md), one deep import per icon so
 * the bundle holds only these (the package's `icons/*` export). `ui/Icon.svelte` renders by
 * key. To add an icon, add its import and key here; keys are Lucide's own kebab-case names
 * (https://lucide.dev/icons).
 */
import type { LucideIcon } from '@lucide/svelte';
import ArrowDown from '@lucide/svelte/icons/arrow-down';
import ArrowLeft from '@lucide/svelte/icons/arrow-left';
import ArrowRight from '@lucide/svelte/icons/arrow-right';
import ArrowUp from '@lucide/svelte/icons/arrow-up';
import Ban from '@lucide/svelte/icons/ban';
import Car from '@lucide/svelte/icons/car';
import CaseSensitive from '@lucide/svelte/icons/case-sensitive';
import Check from '@lucide/svelte/icons/check';
import ChevronDown from '@lucide/svelte/icons/chevron-down';
import ChevronLeft from '@lucide/svelte/icons/chevron-left';
import ChevronRight from '@lucide/svelte/icons/chevron-right';
import ChevronUp from '@lucide/svelte/icons/chevron-up';
import ChevronsUpDown from '@lucide/svelte/icons/chevrons-up-down';
import Circle from '@lucide/svelte/icons/circle';
import CircleAlert from '@lucide/svelte/icons/circle-exclamation-point';
import CircleCheck from '@lucide/svelte/icons/circle-check';
import CircleHelp from '@lucide/svelte/icons/circle-question-mark';
import CircleDot from '@lucide/svelte/icons/circle-dot';
import CircleX from '@lucide/svelte/icons/circle-x';
import Columns2 from '@lucide/svelte/icons/columns-2';
import Copy from '@lucide/svelte/icons/copy';
import Focus from '@lucide/svelte/icons/focus';
import CornerDownRight from '@lucide/svelte/icons/corner-down-right';
import Download from '@lucide/svelte/icons/download';
import Ellipsis from '@lucide/svelte/icons/ellipsis';
import ExternalLink from '@lucide/svelte/icons/external-link';
import Eye from '@lucide/svelte/icons/eye';
import EyeOff from '@lucide/svelte/icons/eye-off';
import FolderOpen from '@lucide/svelte/icons/folder-open';
import Funnel from '@lucide/svelte/icons/funnel';
import Grid2x2 from '@lucide/svelte/icons/grid-2x2';
import Group from '@lucide/svelte/icons/group';
import Hand from '@lucide/svelte/icons/hand';
import Info from '@lucide/svelte/icons/info';
import Layers2 from '@lucide/svelte/icons/layers-2';
import ListRestart from '@lucide/svelte/icons/list-restart';
import LoaderCircle from '@lucide/svelte/icons/loader-circle';
import Lock from '@lucide/svelte/icons/lock';
import LogOut from '@lucide/svelte/icons/log-out';
import LockOpen from '@lucide/svelte/icons/lock-open';
import ScrollText from '@lucide/svelte/icons/scroll-text';
import Maximize from '@lucide/svelte/icons/maximize';
import Menu from '@lucide/svelte/icons/menu';
import Minus from '@lucide/svelte/icons/minus';
import MousePointer2 from '@lucide/svelte/icons/mouse-pointer-2';
import Pencil from '@lucide/svelte/icons/pencil';
import Pin from '@lucide/svelte/icons/pin';
import Plus from '@lucide/svelte/icons/plus';
import Redo2 from '@lucide/svelte/icons/redo-2';
import RefreshCw from '@lucide/svelte/icons/refresh-cw';
import RotateCcw from '@lucide/svelte/icons/rotate-ccw';
import Scan from '@lucide/svelte/icons/scan';
import Search from '@lucide/svelte/icons/search';
import Settings from '@lucide/svelte/icons/settings';
import History from '@lucide/svelte/icons/history';
import Square from '@lucide/svelte/icons/square';
import SquareDashed from '@lucide/svelte/icons/square-dashed';
import Trash from '@lucide/svelte/icons/trash';
import TriangleAlert from '@lucide/svelte/icons/triangle-exclamation-point';
import Type from '@lucide/svelte/icons/type';
import Undo2 from '@lucide/svelte/icons/undo-2';
import Upload from '@lucide/svelte/icons/upload';
import X from '@lucide/svelte/icons/x';
import ZoomIn from '@lucide/svelte/icons/zoom-in';
import ZoomOut from '@lucide/svelte/icons/zoom-out';
import Archive from '@lucide/svelte/icons/archive';
import BookImage from '@lucide/svelte/icons/book-image';
import Clock from '@lucide/svelte/icons/clock';
import FileText from '@lucide/svelte/icons/file-text';
import FolderCog from '@lucide/svelte/icons/folder-cog';
import Heart from '@lucide/svelte/icons/heart';
import Images from '@lucide/svelte/icons/images';
import MapIcon from '@lucide/svelte/icons/map';
import MapPin from '@lucide/svelte/icons/map-pin';
import SquareStack from '@lucide/svelte/icons/square-stack';
import Tag from '@lucide/svelte/icons/tag';
import Users from '@lucide/svelte/icons/users';
import UserCog from '@lucide/svelte/icons/user-cog';
import Flag from '@lucide/svelte/icons/flag';
import ScanFace from '@lucide/svelte/icons/scan-face';
import ScanSearch from '@lucide/svelte/icons/scan-search';
import ScanEye from '@lucide/svelte/icons/scan-eye';
import CalendarClock from '@lucide/svelte/icons/calendar-clock';
import Route from '@lucide/svelte/icons/route';
import Send from '@lucide/svelte/icons/send';
import LayoutGrid from '@lucide/svelte/icons/layout-grid';
import Image from '@lucide/svelte/icons/image';
import ImageOff from '@lucide/svelte/icons/image-off';
import ImageMinus from '@lucide/svelte/icons/image-minus';
import Merge from '@lucide/svelte/icons/merge';
import Split from '@lucide/svelte/icons/split';
import UserRound from '@lucide/svelte/icons/user-round';
import UserRoundX from '@lucide/svelte/icons/user-round-x';
import CirclePlay from '@lucide/svelte/icons/circle-play';
import FileImage from '@lucide/svelte/icons/file-image';
import Smile from '@lucide/svelte/icons/smile';
import SlidersHorizontal from '@lucide/svelte/icons/sliders-horizontal';
import LocateFixed from '@lucide/svelte/icons/locate-fixed';
import Play from '@lucide/svelte/icons/play';
import Video from '@lucide/svelte/icons/video';
import Shapes from '@lucide/svelte/icons/shapes';
import Calendar from '@lucide/svelte/icons/calendar';
import Link from '@lucide/svelte/icons/link';
import Unlink from '@lucide/svelte/icons/unlink';
import CalendarDays from '@lucide/svelte/icons/calendar-days';
import Plane from '@lucide/svelte/icons/plane';
import Music from '@lucide/svelte/icons/music';
import Palette from '@lucide/svelte/icons/palette';
import Pause from '@lucide/svelte/icons/pause';
import Sparkles from '@lucide/svelte/icons/sparkles';
import Bookmark from '@lucide/svelte/icons/bookmark';
import BrushCleaning from '@lucide/svelte/icons/brush-cleaning';
import ChartColumn from '@lucide/svelte/icons/chart-column';
import FolderTree from '@lucide/svelte/icons/folder-tree';
import Globe from '@lucide/svelte/icons/globe';
import HeartPulse from '@lucide/svelte/icons/heart-pulse';
import Command from '@lucide/svelte/icons/command';
import Keyboard from '@lucide/svelte/icons/keyboard';
import Import from '@lucide/svelte/icons/import';
import ListChecks from '@lucide/svelte/icons/list-checks';
import Workflow from '@lucide/svelte/icons/workflow';
import BookOpen from '@lucide/svelte/icons/book-open';
import Grid3x3 from '@lucide/svelte/icons/grid-3x3';
import LayoutDashboard from '@lucide/svelte/icons/layout-dashboard';
import Printer from '@lucide/svelte/icons/printer';
import Crop from '@lucide/svelte/icons/crop';
import LayoutTemplate from '@lucide/svelte/icons/layout-template';
import Replace from '@lucide/svelte/icons/replace';
import Captions from '@lucide/svelte/icons/captions';
import Highlighter from '@lucide/svelte/icons/highlighter';
import Scissors from '@lucide/svelte/icons/scissors';
import Timer from '@lucide/svelte/icons/timer';
import MessageCircle from '@lucide/svelte/icons/message-circle';
import Share2 from '@lucide/svelte/icons/share-2';
import UserPlus from '@lucide/svelte/icons/user-plus';
import Mail from '@lucide/svelte/icons/mail';
import QrCode from '@lucide/svelte/icons/qr-code';
import Smartphone from '@lucide/svelte/icons/smartphone';
import ShieldCheck from '@lucide/svelte/icons/shield-check';

export const ICONS = {
  'arrow-down': ArrowDown,
  'arrow-left': ArrowLeft,
  'arrow-right': ArrowRight,
  'arrow-up': ArrowUp,
  ban: Ban,
  'case-sensitive': CaseSensitive,
  check: Check,
  'chevron-down': ChevronDown,
  'chevron-left': ChevronLeft,
  'chevron-right': ChevronRight,
  'chevron-up': ChevronUp,
  'chevrons-up-down': ChevronsUpDown,
  circle: Circle,
  'circle-alert': CircleAlert,
  'circle-check': CircleCheck,
  'circle-dot': CircleDot,
  'circle-help': CircleHelp,
  'circle-x': CircleX,
  copy: Copy,
  'corner-down-right': CornerDownRight,
  download: Download,
  ellipsis: Ellipsis,
  'external-link': ExternalLink,
  eye: Eye,
  'eye-off': EyeOff,
  'folder-open': FolderOpen,
  smile: Smile,
  funnel: Funnel,
  group: Group,
  hand: Hand,
  info: Info,
  'layers-2': Layers2,
  'list-restart': ListRestart,
  'loader-circle': LoaderCircle,
  lock: Lock,
  'log-out': LogOut,
  unlock: LockOpen,
  audit: ScrollText,
  users: UserCog,
  maximize: Maximize,
  menu: Menu,
  minus: Minus,
  'grid-2x2': Grid2x2,
  'image-minus': ImageMinus,
  'mouse-pointer-2': MousePointer2,
  pencil: Pencil,
  pin: Pin,
  plus: Plus,
  'redo-2': Redo2,
  'refresh-cw': RefreshCw,
  'rotate-ccw': RotateCcw,
  scan: Scan,
  history: History,
  search: Search,
  settings: Settings,
  square: Square,
  'square-dashed': SquareDashed,
  trash: Trash,
  'triangle-alert': TriangleAlert,
  type: Type,
  'undo-2': Undo2,
  upload: Upload,
  x: X,
  'zoom-in': ZoomIn,
  'zoom-out': ZoomOut,
  // The library: keyed by what they mean. A tile looks its served `badges` values up here, so
  // `archived` and `location` are badge names too.
  library: Images,
  favourite: Heart,
  colour: Palette,
  map: MapIcon,
  location: MapPin,
  album: BookImage,
  'smart-album': FolderCog,
  keyword: Tag,
  recent: Clock,
  people: Users,
  duplicates: SquareStack,
  archived: Archive,
  // `live`, `raw` and `edited` are badge names too (a photo that is several files).
  live: CirclePlay,
  raw: FileImage,
  edited: SlidersHorizontal,
  metadata: FileText,
  // The viewer: the pick mark, and the faces drawn over a photo.
  pick: Flag,
  faces: ScanFace,
  // Photos side by side (the compare view), and zoom to the sharpest face or the subject (the viewer's focus key).
  compare: Columns2,
  'focus-face': Focus,
  // The sharpness grid drawn over a photo (the viewer's focus overlay).
  'focus-overlay': ScanEye,
  // Editing a photo's metadata, and sending a selection to a training project.
  'capture-time': CalendarClock,
  track: Route,
  send: Send,
  // A labelling workspace (the project kind that finds, labels and trains), beside `library`.
  workspace: LayoutGrid,
  // People: a person with no picture, the faces of a person, merge and split, forget, a cover.
  person: UserRound,
  merge: Merge,
  split: Split,
  'forget-person': UserRoundX,
  cover: Image,
  'no-photo': ImageOff,
  // A video beside its route: play it, the video itself, and keeping the map on the moving dot.
  play: Play,
  video: Video,
  follow: LocateFixed,
  // The things a photo was recognised as (pets, places, scenes).
  things: Shapes,
  // Vehicles, found by their plate text.
  car: Car,
  // Create: a calendar and the link to one that is connected or let go.
  calendar: Calendar,
  link: Link,
  unlink: Unlink,
  // Events (a day or an occasion) and trips (a journey away from home).
  events: CalendarDays,
  trip: Plane,
  // Memories: the memories themselves, a music track, and pausing the slideshow.
  memories: Sparkles,
  music: Music,
  pause: Pause,
  // Chapter 9: the folder tree, tidying up, importing, rules, and the pages about running the library.
  // The command palette and the shortcut sheet.
  keyboard: Keyboard,
  command: Command,
  // The model asked what a photo shows (the viewer's "What is this?").
  'look-up': ScanSearch,
  // A search kept to run again.
  'saved-search': Bookmark,
  folders: FolderTree,
  cleanup: BrushCleaning,
  imports: Import,
  rules: Workflow,
  health: HeartPulse,
  jobs: ListChecks,
  statistics: ChartColumn,
  outbound: Globe,
  // Prints and books: the area itself and the kinds of document it makes.
  prints: Printer,
  book: BookOpen,
  collage: LayoutDashboard,
  'contact-sheet': Grid3x3,
  crop: Crop,
  layout: LayoutTemplate,
  swap: Replace,
  // Video: its length on a tile, its captions, the trim and the highlight (a Live Photo is `live`).
  duration: Timer,
  captions: Captions,
  trim: Scissors,
  highlight: Highlighter,
  // Sharing: the share act, adding a person, email and a comment. A group of accounts is
  // `people`, the time left on a link `recent`, a like `favourite` (one shape per meaning).
  share: Share2,
  'user-plus': UserPlus,
  mail: Mail,
  'message-circle': MessageCircle,
  smartphone: Smartphone,
  'shield-check': ShieldCheck,
  'qr-code': QrCode,
} satisfies Record<string, LucideIcon>;

export type IconName = keyof typeof ICONS;
