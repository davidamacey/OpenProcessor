import CoreGraphics
import OPPhoneCore

/// One rectangle of a picture to draw over, in points of the frame the picture is shown in.
struct CoverRect: Equatable {
  let left: CGFloat
  let top: CGFloat
  let width: CGFloat
  let height: CGFloat
  let blur: Bool
}

/// What the server said to draw over one photo's picture; unknown until its detail has been read. The phone
/// draws what is served and decides nothing.
enum PictureCover: Equatable {
  /// Not read yet, or the read failed: nothing says what the picture shows, so it is covered whole.
  case unknown
  /// The boxes of the detail and whether the analysis that finds them has settled.
  case served(boxes: [CoverBox], pending: Bool)

  /// The whole picture is replaced by a placeholder: the boxes are not all known.
  var coversWhole: Bool {
    guard case .served(_, let pending) = self else { return true }
    return pending
  }

  /// Something of the picture is, or may be, covered: a clip of the photo (a video, a Live Photo) is not played and
  /// Live Text does not read it, because neither has boxes of its own here.
  var coversAnything: Bool {
    guard case .served(let boxes, let pending) = self else { return true }
    return pending || !boxes.isEmpty
  }

  /// The rectangles for `boxes` of a picture of `aspect` (width over height) shown centred in `frame`: fitted whole,
  /// or with `fill` filling the frame and cropped (a grid tile), where the rectangles may reach outside the frame.
  /// A picture or a box that cannot be placed is covered whole.
  static func rects(boxes: [CoverBox], aspect: Double, in frame: CGSize, fill: Bool = false) -> [CoverRect] {
    let whole = [CoverRect(left: 0, top: 0, width: frame.width, height: frame.height, blur: false)]
    guard aspect.isFinite, aspect > 0, frame.width > 0, frame.height > 0 else { return whole }
    let heightBound = (Double(frame.width / frame.height) > aspect) != fill
    let pictureWidth = heightBound ? Double(frame.height) * aspect : Double(frame.width)
    let pictureHeight = heightBound ? Double(frame.height) : Double(frame.width) / aspect
    let originX = (Double(frame.width) - pictureWidth) / 2
    let originY = (Double(frame.height) - pictureHeight) / 2
    var rects: [CoverRect] = []
    for box in boxes {
      let left = max(box.x1, 0)
      let top = max(box.y1, 0)
      let right = min(box.x2, 1)
      let bottom = min(box.y2, 1)
      // A box that encloses nothing (or is not a number) cannot be placed: the picture is covered whole.
      guard right > left, bottom > top else { return whole }
      rects.append(
        CoverRect(
          left: originX + left * pictureWidth, top: originY + top * pictureHeight,
          width: (right - left) * pictureWidth, height: (bottom - top) * pictureHeight,
          blur: box.style == .blur))
    }
    return rects
  }
}
