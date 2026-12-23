import XCTest

/// A picture of the whole screen with its pixels upright.
///
/// The simulator hands over the panel's pixels, which stay in portrait when the device is turned; the `UIImage` of an
/// `XCUIScreenshot` says in `imageOrientation` how to turn them
/// (https://developer.apple.com/documentation/uikit/uiimage/orientation). `XCUIApplication.screenshot()` cuts the app's
/// landscape rectangle out of the pixels that were not turned, so most of the screen is lost, and `pngRepresentation`
/// writes pixels as they are. So the screen itself is taken (`XCUIScreen.main`) and drawn once, which applies the
/// orientation; fastlane's SnapshotHelper does the same (`fixLandscapeOrientation`).
struct ScreenPicture {
  enum Shape: String, CustomStringConvertible {
    case portrait, landscape

    var description: String { rawValue }

    func fits(_ size: CGSize) -> Bool { self == .landscape ? size.width > size.height : size.height > size.width }
  }

  let image: UIImage

  @MainActor
  static func take() -> ScreenPicture { ScreenPicture(drawing: XCUIScreen.main.screenshot().image) }

  init(drawing source: UIImage) {
    image = Self.canvas(source.size, scale: source.scale).image { _ in source.draw(at: .zero) }
  }

  private static func canvas(_ size: CGSize, scale: CGFloat) -> UIGraphicsImageRenderer {
    let format = UIGraphicsImageRendererFormat()
    format.scale = scale
    format.opaque = true
    format.preferredRange = .standard
    return UIGraphicsImageRenderer(size: size, format: format)
  }

  /// Why this is not a picture of the whole window in that shape, or nil.
  func fault(expecting shape: Shape, window: CGSize) -> String? {
    guard shape.fits(window) else { return "the app's window is \(window), not \(shape)" }
    guard let pixels = image.cgImage else { return "the picture has no pixels" }
    let size = CGSize(width: CGFloat(pixels.width) / image.scale, height: CGFloat(pixels.height) / image.scale)
    guard image.imageOrientation == .up, size == window else {
      return "the picture is \(size) (orientation \(image.imageOrientation.rawValue)), the window \(window)"
    }
    return nil
  }

  /// The rectangles (in points) that hold one flat colour. Where the app says a text is, an upright picture has
  /// letters; a picture that is turned or cut off has background in at least one of those places.
  func blank(among places: [CGRect]) -> [CGRect] { places.filter { contrast(in: $0) < 48 } }

  /// The brightest minus the darkest pixel (0 to 255) of a rectangle given in points.
  private func contrast(in place: CGRect) -> Int {
    let scaled = CGRect(
      x: place.minX * image.scale, y: place.minY * image.scale, width: place.width * image.scale,
      height: place.height * image.scale
    ).integral
    guard let part = image.cgImage?.cropping(to: scaled) else { return 0 }
    var grey = [UInt8](repeating: 0, count: part.width * part.height)
    let drawn = grey.withUnsafeMutableBytes { bytes -> Bool in
      guard
        let context = CGContext(
          data: bytes.baseAddress, width: part.width, height: part.height, bitsPerComponent: 8, bytesPerRow: part.width,
          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
      else { return false }
      context.draw(part, in: CGRect(x: 0, y: 0, width: part.width, height: part.height))
      return true
    }
    guard drawn, let low = grey.min(), let high = grey.max() else { return 0 }
    return Int(high) - Int(low)
  }

  /// The fault this type exists for: the same canvas with the content a quarter turn off, cut at the canvas' edge.
  func quarterTurned() -> ScreenPicture {
    let size = image.size
    let turned = Self.canvas(size, scale: image.scale).image { context in
      context.cgContext.translateBy(x: size.height, y: 0)
      context.cgContext.rotate(by: .pi / 2)
      image.draw(at: .zero)
    }
    return ScreenPicture(drawing: turned)
  }
}
