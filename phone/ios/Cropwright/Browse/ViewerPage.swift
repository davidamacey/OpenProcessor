import AVKit
import OPPhoneCore
import Observation
import SwiftUI

extension AVURLAsset {
  /// A downloaded clip. The core keeps it without an extension, and the player picks its parser by extension unless it is
  /// told the type; the server may have sent none, or a general one.
  static func playing(_ file: OriginalFile) -> AVURLAsset {
    let served = file.contentType ?? ""
    let type = served.hasPrefix("video/") ? served : "video/mp4"
    return AVURLAsset(
      url: URL(fileURLWithPath: file.path), options: [AVURLAssetOverrideMIMETypeKey: type])
  }
}

/// Hears the core's download progress on whatever thread it runs on.
private final class ProgressRelay: TransferListener, Sendable {
  let handler: @Sendable (UInt64, UInt64?) -> Void

  init(handler: @escaping @Sendable (UInt64, UInt64?) -> Void) { self.handler = handler }

  func progress(doneBytes: UInt64, totalBytes: UInt64?) { handler(doneBytes, totalBytes) }
}

/// One photo of the viewer: its preview, and the downloads the person starts (the stored original, a
/// video, a Live Photo's clip). Videos and clips play from the downloaded file: the server serves no
/// signed media addresses yet, and the player cannot be given the bearer header.
@MainActor
@Observable
final class PageModel {
  enum Preview {
    case loading
    case ready(UIImage)
    case failed(String)
  }

  enum Transfer: Equatable {
    case idle
    case running(Double?)
    case failed(String)
  }

  let imageId: String
  let photo: Photo?
  /// What shows until the preview arrives: the thumbnail if it is in memory, else the ThumbHash.
  let standIn: UIImage?
  private(set) var preview: Preview = .loading
  private(set) var original: UIImage?
  private(set) var hdrPlan: HdrOriginalPlan = .standard
  let liveText = LiveTextModel()
  private(set) var transfer: Transfer = .idle
  private(set) var player: AVPlayer?
  private(set) var sizeBytes: UInt64?
  /// What the server said to draw over the picture; unknown (covered whole) until the detail has been read.
  private(set) var cover: PictureCover = .unknown
  /// Why the cover could not be read, while the picture stays covered for that reason.
  private(set) var coverFailure: String?
  private let viewer: ViewerModel
  private let hdr: HdrContext
  private var token = CancelToken()

  /// One sentence of something that failed on this page; the identifier says what failed.
  struct Failure: Identifiable {
    let id: String
    let sentence: String
  }

  /// What failed, each sentence once: a server that is away fails the cover, the picture and a download alike.
  var failures: [Failure] {
    var all: [Failure] = []
    if let coverFailure { all.append(Failure(id: "viewer.cover.failure", sentence: coverFailure)) }
    if case .failed(let sentence) = preview { all.append(Failure(id: "viewer.failure", sentence: sentence)) }
    if case .failed(let sentence) = transfer { all.append(Failure(id: "viewer.transfer.failure", sentence: sentence)) }
    return all.enumerated().filter { index, failure in
      !all.prefix(index).contains { $0.sentence == failure.sentence }
    }.map(\.element)
  }

  /// Whether the bar under the picture has something to say or offer; an empty bar would only hide the picture's edge.
  var hasControls: Bool {
    if case .running = transfer { return true }
    return !failures.isEmpty || player != nil || original == nil || photo?.media == .video || photo?.media == .live
  }

  init(viewer: ViewerModel, imageId: String) {
    self.viewer = viewer
    self.imageId = imageId
    hdr = viewer.hdr
    let held = viewer.read(imageId)
    photo = held
    standIn = viewer.hub.loader.cached(imageId, .thumbnail) ?? PictureMaking.placeholder(held?.thumbhash)
  }

  func loadPreview() async {
    switch await viewer.hub.loader.image(imageId, kind: .preview) {
    case .image(let image): preview = .ready(image)
    case .failed(let sentence): preview = .failed(sentence)
    case .gone: viewer.remove(imageId)
    case .skipped: break
    }
  }

  /// What to draw over the picture, from the photo's detail; a read that failed leaves the picture covered whole,
  /// says why, and is tried again by the person or when the page next becomes the current one.
  func loadCover() async {
    if case .served(_, false) = cover { return }
    coverFailure = nil
    do {
      let info = try await viewer.info(for: imageId)
      cover = .served(boxes: info.redact, pending: info.redactPending)
    } catch PhoneError.Gone {
      viewer.remove(imageId)
    } catch PhoneError.Cancelled {
      return
    } catch {
      coverFailure = BrowseWords.sentence(for: error)
    }
  }

  /// Try again: the cover, and the picture if it failed too.
  func retry() async {
    if case .failed = preview {
      preview = .loading
      await loadPreview()
    }
    await loadCover()
  }

  /// The original's size, for the button; the info sheet asks the same call, which keeps its answer.
  func loadSize() async {
    sizeBytes = try? await viewer.info(for: imageId).fileSizeBytes
  }

  /// The viewer shows this page: whether the person is on it now (Live Text waits for the pause).
  var isCurrent: Bool { viewer.current == imageId }

  /// The picture Live Text reads: the stored original once shown, else the preview.
  var analysable: UIImage? {
    if let original { return original }
    if case .ready(let image) = preview { return image }
    return nil
  }

  /// Whether the picture on screen is high dynamic range (what the decoder made of the file, not a claim).
  var showsHdr: Bool { original?.isHighDynamicRange == true }

  /// An HDR photo on a free network shows its stored original by itself; on a metered one the button asks first.
  func planOriginal() async {
    let link = await hdr.link.cost()
    let held = await viewer.hub.ownCopy.holds(imageId: imageId)
    hdrPlan = HdrPolicy.plan(for: photo?.hdrKind, link: link, ownCopy: held)
    if hdrPlan == .own {
      if await showOwnCopy() { return }
      // The phone could not give its copy just now (it is only in iCloud): the stored original is the source.
      hdrPlan = HdrPolicy.plan(for: photo?.hdrKind, link: link, ownCopy: false)
    }
    if hdrPlan == .load, original == nil { await showOriginal() }
  }

  /// The person's own copy, decoded with HDR preferred; false when the phone gave nothing to show.
  private func showOwnCopy() async -> Bool {
    if original != nil { return true }
    guard let data = await viewer.hub.ownCopy.data(imageId: imageId),
      let image = await HdrDecoding.decode(data: data)
    else { return false }
    original = image
    return true
  }

  func showOriginal() async {
    guard let file = await download(.original) else { return }
    if photo?.hdrKind?.isHdr == true { original = await HdrDecoding.decode(path: file.path) }
    if original == nil { original = await PictureMaking.downsampled(path: file.path) }
    if original == nil { transfer = .failed(String(localized: "This picture could not be read.")) }
  }

  /// Play a video, or a Live Photo's clip, from its downloaded file.
  func play(_ part: MediaPart) async {
    guard !cover.coversAnything, let file = await download(part) else { return }
    let player = AVPlayer(playerItem: AVPlayerItem(asset: AVURLAsset.playing(file)))
    self.player = player
    player.play()
  }

  func stop() {
    player?.pause()
    player = nil
  }

  func cancelTransfer() { token.cancel() }

  func leave() {
    token.cancel()
    stop()
  }

  private func download(_ part: MediaPart) async -> OriginalFile? {
    if let stub = hdr.stub, part == .original { return stub.file() }
    token = CancelToken()
    transfer = .running(nil)
    let relay = ProgressRelay { [weak self] done, total in
      Task { @MainActor in self?.progressed(done, total) }
    }
    do {
      let file = try await viewer.hub.browse.original(imageId: imageId, part: part, listener: relay, cancel: token)
      transfer = .idle
      return file
    } catch PhoneError.Gone {
      viewer.remove(imageId)
    } catch PhoneError.Cancelled {
      transfer = .idle
    } catch {
      transfer = .failed(BrowseWords.sentence(for: error))
    }
    return nil
  }

  private func progressed(_ done: UInt64, _ total: UInt64?) {
    guard case .running = transfer else { return }
    transfer = .running(total.map { Double(done) / Double(max($0, 1)) })
  }
}

/// What restarts a page's Live Text wait: arriving on or leaving the page, and a new picture on it.
private struct LiveTextTrigger: Hashable {
  // periphery:ignore - the two fields are the identity `.task(id:)` compares; nothing reads them
  let current: Bool
  // periphery:ignore - see above
  let picture: ObjectIdentifier?
  // periphery:ignore - see above
  let covered: Bool
}

struct ViewerPage: View {
  @Environment(\.pageSides) private var sides
  @State private var page: PageModel

  init(viewer: ViewerModel, imageId: String) {
    _page = State(initialValue: PageModel(viewer: viewer, imageId: imageId))
  }

  var body: some View {
    ZStack(alignment: .bottom) {
      picture
        .overlay(alignment: .topLeading) { hdrBadge }
      if page.hasControls {
        // Held sideways at the largest text size, two sentences and their buttons are taller than the screen.
        ViewThatFits(in: .vertical) {
          controls
          ScrollView { controls }
        }
        .background(.ultraThinMaterial)
      }
    }
    .task { await page.loadPreview() }
    .task(id: page.isCurrent) { await page.loadCover() }
    .task { await page.loadSize() }
    .task { await page.planOriginal() }
    .task(
      id: LiveTextTrigger(
        current: page.isCurrent, picture: page.analysable.map(ObjectIdentifier.init),
        covered: page.cover.coversAnything)
    ) {
      // Live Text reads the picture itself, text on a covered plate included: it waits for a plain picture.
      guard page.isCurrent, !page.cover.coversAnything, let image = page.analysable else { return }
      await page.liveText.settle(on: image)
    }
    .onDisappear { page.leave() }
  }

  @ViewBuilder private var picture: some View {
    if let player = page.player, !page.cover.coversAnything {
      VideoPlayer(player: player)
    } else {
      CoveredPicture(cover: page.cover, aspect: page.photo?.aspect ?? 0, image: page.analysable) {
        stills
      }
    }
  }

  @ViewBuilder private var stills: some View {
    if let original = page.original {
      still(original)
    } else if case .ready(let image) = page.preview {
      still(image)
    } else if let standIn = page.standIn {
      still(standIn)
    } else {
      Color.clear
    }
  }

  private func still(_ image: UIImage) -> some View {
    StillImage(image: image, label: page.photo?.alt ?? "", analysis: page.liveText.analysis)
      .frame(maxWidth: .infinity, maxHeight: .infinity)
  }

  @ViewBuilder private var hdrBadge: some View {
    if page.showsHdr {
      Text("HDR")
        .font(.caption.bold())
        .padding(.horizontal, 8)
        .padding(.vertical, 2)
        .background(.ultraThinMaterial, in: Capsule())
        .padding(8)
        .padding(sides)
        .accessibilityLabel(Text("This photo is shown in high dynamic range"))
        .accessibilityIdentifier("viewer.hdr")
    }
  }

  @ViewBuilder private var controls: some View {
    VStack(spacing: 8) {
      ForEach(page.failures) { failure in
        Text(verbatim: failure.sentence).font(.footnote).fixedSize(horizontal: false, vertical: true)
          .accessibilityIdentifier(failure.id)
      }
      if page.coverFailure != nil {
        Button("Try again") { Task { await page.retry() } }
          .buttonStyle(.bordered)
          .accessibilityIdentifier("viewer.cover.retry")
      }
      if case .running(let fraction) = page.transfer {
        running(fraction)
      } else {
        actions
      }
    }
    .modifier(PageBar(alignment: .center))
  }

  private func running(_ fraction: Double?) -> some View {
    HStack {
      ProgressView(value: fraction) {
        Text("Downloading")
      }
      Button("Cancel") { page.cancelTransfer() }
        .accessibilityIdentifier("viewer.cancel")
    }
  }

  @ViewBuilder private var actions: some View {
    HStack {
      if page.player != nil {
        Button("Stop", systemImage: "stop.fill") { page.stop() }
          .accessibilityIdentifier("viewer.stop")
      } else if page.cover.coversAnything, page.photo?.media == .video || page.photo?.media == .live {
        Text("Clips are not played while something in this photo is covered.")
          .font(.footnote)
          .accessibilityIdentifier("viewer.clips.withheld")
      } else {
        switch page.photo?.media {
        case .video:
          Button("Play video", systemImage: "play.fill") { Task { await page.play(.original) } }
            .accessibilityIdentifier("viewer.play")
        case .live:
          Button("Play Live Photo", systemImage: "livephoto.play") { Task { await page.play(.motion) } }
            .accessibilityIdentifier("viewer.live")
        case .photo, .none:
          EmptyView()
        }
        if page.photo?.media != .video, page.original == nil { originalButton }
      }
    }
    .buttonStyle(.bordered)
  }

  private var originalButton: some View {
    Button {
      Task { await page.showOriginal() }
    } label: {
      originalLabel
    }
    .accessibilityIdentifier("viewer.original")
  }

  private var originalLabel: Text {
    let askFirst = page.hdrPlan == .askFirst
    guard let bytes = page.sizeBytes else {
      if askFirst { return Text("Show HDR original") }
      return Text("Show original")
    }
    let size = ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    if askFirst { return Text("Show HDR original (\(size))") }
    return Text("Show original (\(size))")
  }
}
