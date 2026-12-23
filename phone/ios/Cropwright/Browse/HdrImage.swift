import ImageIO
import Network
import OPPhoneCore
import SwiftUI
import UIKit
import os

extension PhotoHdr {
  /// Whether the server read the file as carrying HDR (a gain map, PQ or HLG).
  var isHdr: Bool { self != .sdr }
}

/// What the network costs the person right now: Wi-Fi and the like against cellular, a hotspot or Low Data Mode.
enum LinkCost: Sendable, Equatable {
  case unmetered
  case metered
}

/// Reads the cost of the current network.
protocol LinkReading: Sendable {
  func cost() async -> LinkCost
}

/// The system's own answer, from the first path `NWPathMonitor` reports
/// (https://developer.apple.com/documentation/network/nwpathmonitor): offline counts as metered, so nothing large
/// starts by itself without a network that is known to be free.
struct SystemLink: LinkReading {
  private struct Holder: @unchecked Sendable { let monitor: NWPathMonitor }

  func cost() async -> LinkCost {
    await withCheckedContinuation { continuation in
      let holder = Holder(monitor: NWPathMonitor())
      let answered = OSAllocatedUnfairLock(initialState: false)
      holder.monitor.pathUpdateHandler = { path in
        let first = answered.withLock { done -> Bool in
          defer { done = true }
          return !done
        }
        guard first else { return }
        holder.monitor.cancel()
        let free = path.status == .satisfied && !path.isExpensive && !path.isConstrained
        continuation.resume(returning: free ? .unmetered : .metered)
      }
      holder.monitor.start(queue: DispatchQueue(label: "cropwright.link"))
    }
  }
}

/// How the stored original of a photo comes to the screen.
enum HdrOriginalPlan: Equatable {
  /// Not an HDR photo: the preview stays, the original on request, as before.
  case standard
  /// An HDR photo the phone holds its own copy of: that copy shows in HDR, with no network and nothing to ask.
  case own
  /// An HDR photo on a free network: the stored original loads by itself and shows in HDR.
  case load
  /// An HDR photo on a metered network: the person asks first.
  case askFirst
}

enum HdrPolicy {
  /// The server's `hdr_kind`, the phone's own copy and the network decide; the phone decides nothing else about
  /// HDR. The source order is the person's own copy, then the stored original (by itself on a free network, on
  /// request on a metered one).
  static func plan(for kind: PhotoHdr?, link: LinkCost, ownCopy: Bool) -> HdrOriginalPlan {
    guard let kind, kind.isHdr else { return .standard }
    if ownCopy { return .own }
    return link == .unmetered ? .load : .askFirst
  }
}

enum HdrDecoding {
  /// A stored original decoded from its data with HDR preferred and no larger than `maxPixel` on the long side
  /// (a 48 megapixel photo would not fit in memory whole). `UIImageReader` keeps a gain map or a PQ or HLG
  /// image as HDR: https://developer.apple.com/documentation/uikit/uiimagereader
  @concurrent
  static func decode(path: String, maxPixel: CGFloat = 4096) async -> UIImage? {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe) else { return nil }
    return await decode(data: data, maxPixel: maxPixel)
  }

  /// The same from data in memory (the phone's own copy arrives as data, not as a file).
  @concurrent
  static func decode(data: Data, maxPixel: CGFloat = 4096) async -> UIImage? {
    var configuration = UIImageReader.Configuration()
    #if targetEnvironment(simulator)
      // The simulator cannot make the surface an HDR decode needs (IOSurfaceCreate fails) and hands back a black picture.
      configuration.prefersHighDynamicRange = false
    #else
      configuration.prefersHighDynamicRange = true
    #endif
    // A thumbnail is made by ImageIO's scaler, which drops a gain map: only a file too large to hold whole is cut.
    if longSide(of: data) > maxPixel {
      configuration.preferredThumbnailSize = CGSize(width: maxPixel, height: maxPixel)
    }
    return await UIImageReader(configuration: configuration).image(data: data)
  }

  private static func longSide(of data: Data) -> CGFloat {
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
      let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let width = properties[kCGImagePropertyPixelWidth] as? CGFloat,
      let height = properties[kCGImagePropertyPixelHeight] as? CGFloat
    else { return 0 }
    return max(width, height)
  }
}

/// A still picture in a view that allows high dynamic range (`preferredImageDynamicRange`), with the Live Text
/// interaction on it. An SDR image looks the same in it as in a plain image view.
struct StillImage: UIViewRepresentable {
  let image: UIImage
  let label: String
  let analysis: LiveTextResult?

  func makeCoordinator() -> LiveTextInteraction { LiveTextInteraction() }

  func makeUIView(context: Context) -> UIImageView {
    let view = UIImageView()
    view.contentMode = .scaleAspectFit
    view.isUserInteractionEnabled = true
    view.isAccessibilityElement = true
    view.accessibilityTraits = .image
    view.accessibilityIdentifier = "viewer.picture"
    view.preferredImageDynamicRange = .high
    view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
    view.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
    context.coordinator.attach(to: view)
    return view
  }

  func updateUIView(_ view: UIImageView, context: Context) {
    if view.image !== image { view.image = image }
    view.accessibilityLabel = label
    context.coordinator.show(analysis)
  }

  func sizeThatFits(_ proposal: ProposedViewSize, uiView: UIImageView, context: Context) -> CGSize? {
    CGSize(width: proposal.width ?? image.size.width, height: proposal.height ?? image.size.height)
  }
}

/// Stub mode with `-stub-hdr-sample <path> -stub-hdr-kind <gain_map|pq|hlg|none>`: every photo reads as the given
/// kind and its stored original is the file at `path`, so the HDR path can be tried without a server. With
/// `-stub-cellular` (with or without a sample) the network counts as metered in stub mode.
struct HdrStub: Sendable {
  let path: String
  let kind: PhotoHdr

  init?(arguments: [String]) {
    guard StubLaunch(arguments: arguments) != nil,
      let path = StubLaunch.value(of: "-stub-hdr-sample", in: arguments)
    else { return nil }
    self.path = Self.readable(path)
    switch StubLaunch.value(of: "-stub-hdr-kind", in: arguments) {
    case "pq": kind = .pq
    case "hlg": kind = .hlg
    case "none": kind = .sdr
    default: kind = .gainMap
    }
  }

  /// A UI test passes the path of a sample in its own bundle. On a phone the app cannot read another app's
  /// bundle, so the same file name is looked up in the app's own bundle, which holds the samples in Debug builds.
  private static func readable(_ path: String) -> String {
    guard !FileManager.default.isReadableFile(atPath: path) else { return path }
    let name = URL(fileURLWithPath: path)
    return Bundle.main.path(forResource: name.deletingPathExtension().lastPathComponent, ofType: name.pathExtension)
      ?? path
  }

  func photo(_ held: Photo) -> Photo {
    Photo(
      imageId: held.imageId, aspect: held.aspect, thumbhash: held.thumbhash, takenLocal: held.takenLocal,
      takenUtc: held.takenUtc, favourite: held.favourite, inTimeline: held.inTimeline, media: held.media,
      durationS: held.durationS, stackId: held.stackId, stackPick: held.stackPick, badges: held.badges,
      alt: held.alt, updated: held.updated, hdrKind: kind, contentEtag: held.contentEtag)
  }

  func file() -> OriginalFile {
    let size = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? UInt64) ?? 0
    return OriginalFile(path: path, sizeBytes: size, contentType: nil)
  }
}

/// What the viewer's pages read the network and the stub from, in one place.
struct HdrContext: Sendable {
  let link: any LinkReading
  let stub: HdrStub?

  static func live(arguments: [String] = ProcessInfo.processInfo.arguments) -> HdrContext {
    let stub = HdrStub(arguments: arguments)
    guard StubLaunch(arguments: arguments) != nil else { return HdrContext(link: SystemLink(), stub: nil) }
    let cost: LinkCost = arguments.contains("-stub-cellular") ? .metered : .unmetered
    return HdrContext(link: FixedLink(fixed: cost), stub: stub)
  }
}

struct FixedLink: LinkReading {
  let fixed: LinkCost

  func cost() async -> LinkCost { fixed }
}
