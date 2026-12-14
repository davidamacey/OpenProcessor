import UIKit

/// The cover over one grid tile, drawn from what the server served (`PictureCover`): while the boxes are not all known
/// the whole tile is a placeholder, and each box is an opaque fill or a blur of what is behind it. The picture
/// is shown filling the tile and cropped, so the boxes follow the same crop (`PictureCover.rects(... fill: true)`).
/// It draws what is served and decides nothing; the stored bytes are untouched.
final class TileCoverView: UIView {
  private var cover: PictureCover = .unknown
  private var aspect: Double = 0

  override init(frame: CGRect) {
    super.init(frame: frame)
    clipsToBounds = true
    isUserInteractionEnabled = false
  }

  required init?(coder: NSCoder) { fatalError("TileCoverView is made in code") }

  func show(_ cover: PictureCover, aspect: Double) {
    self.cover = cover
    self.aspect = aspect
    setNeedsLayout()
  }

  override func layoutSubviews() {
    super.layoutSubviews()
    subviews.forEach { $0.removeFromSuperview() }
    accessibilityIdentifier = nil
    if cover.coversWhole {
      isHidden = false
      accessibilityIdentifier = "tile.covered"
      addSubview(Self.placeholder(in: bounds))
    } else if case .served(let boxes, _) = cover, !boxes.isEmpty {
      isHidden = false
      for rect in PictureCover.rects(boxes: boxes, aspect: aspect, in: bounds.size, fill: true) {
        let frame = CGRect(x: rect.left, y: rect.top, width: rect.width, height: rect.height)
        addSubview(rect.blur ? Self.blur(frame) : Self.fill(frame))
      }
    } else {
      isHidden = true
    }
  }

  private static let color = UIColor(white: 0.17, alpha: 1)

  private static func fill(_ frame: CGRect) -> UIView {
    let view = UIView(frame: frame)
    view.backgroundColor = color
    view.accessibilityIdentifier = "tile.cover.box"
    return view
  }

  private static func blur(_ frame: CGRect) -> UIView {
    let view = UIVisualEffectView(effect: UIBlurEffect(style: .systemThickMaterialDark))
    view.frame = frame
    view.accessibilityIdentifier = "tile.cover.blur"
    return view
  }

  private static func placeholder(in bounds: CGRect) -> UIView {
    let view = UIView(frame: bounds)
    view.backgroundColor = color
    let icon = UIImageView(image: UIImage(systemName: "eye.slash"))
    icon.tintColor = .secondaryLabel
    icon.contentMode = .scaleAspectFit
    let side = min(bounds.width, bounds.height) * 0.3
    icon.frame = CGRect(x: bounds.midX - side / 2, y: bounds.midY - side / 2, width: side, height: side)
    view.addSubview(icon)
    return view
  }
}
