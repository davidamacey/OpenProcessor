import SwiftUI

/// The served blur and cover drawn over a picture shown fitted in a frame. While the boxes are not all known the
/// whole frame is a placeholder, and the picture is not drawn at all. A blur is the picture again, blurred and
/// masked to the box. It draws what is served and decides nothing; the stored bytes are untouched. With `fill` the
/// picture is shown filling the frame and cropped (a list row's thumbnail), and the boxes follow the crop.
struct CoveredPicture<Picture: View>: View {
  let cover: PictureCover
  let aspect: Double
  let image: UIImage?
  let fill: Bool
  private let picture: Picture

  init(
    cover: PictureCover, aspect: Double, image: UIImage?, fill: Bool = false, @ViewBuilder picture: () -> Picture
  ) {
    self.cover = cover
    self.aspect = aspect
    self.image = image
    self.fill = fill
    self.picture = picture()
  }

  var body: some View {
    GeometryReader { frame in
      if !cover.coversWhole, case .served(let boxes, _) = cover {
        ZStack(alignment: .topLeading) {
          picture
          layer(PictureCover.rects(boxes: boxes, aspect: aspect, in: frame.size, fill: fill), frame: frame.size)
        }
        .clipped()
      } else {
        CoverPlaceholder()
      }
    }
  }

  @ViewBuilder private func layer(_ rects: [CoverRect], frame: CGSize) -> some View {
    ForEach(Array(rects.filter { !$0.blur }.enumerated()), id: \.offset) { _, rect in
      Rectangle()
        .fill(CoverStyleColor.fill)
        .frame(width: rect.width, height: rect.height)
        .offset(x: rect.left, y: rect.top)
        .accessibilityIdentifier("viewer.cover.box")
    }
    let blurred = rects.filter(\.blur)
    if !blurred.isEmpty {
      blurredCopy(of: blurred, frame: frame)
    }
  }

  /// The picture blurred in the shape of the boxes. With no picture in hand the boxes are opaque.
  @ViewBuilder private func blurredCopy(of rects: [CoverRect], frame: CGSize) -> some View {
    if let image {
      Image(uiImage: image)
        .resizable()
        .aspectRatio(contentMode: fill ? .fill : .fit)
        .frame(width: frame.width, height: frame.height)
        .clipped()
        .blur(radius: 24, opaque: true)
        .mask(alignment: .topLeading) {
          ZStack(alignment: .topLeading) {
            ForEach(Array(rects.enumerated()), id: \.offset) { _, rect in
              Rectangle()
                .frame(width: rect.width, height: rect.height)
                .offset(x: rect.left, y: rect.top)
            }
          }
          .frame(width: frame.width, height: frame.height, alignment: .topLeading)
        }
        .accessibilityIdentifier("viewer.cover.blur")
    } else {
      ForEach(Array(rects.enumerated()), id: \.offset) { _, rect in
        Rectangle()
          .fill(CoverStyleColor.fill)
          .frame(width: rect.width, height: rect.height)
          .offset(x: rect.left, y: rect.top)
      }
    }
  }
}

/// What stands where a picture may not be shown: the boxes are unknown or not all found yet.
struct CoverPlaceholder: View {
  var body: some View {
    ZStack {
      CoverStyleColor.fill
      Image(systemName: "eye.slash")
        .font(.largeTitle)
        .foregroundStyle(.secondary)
        .accessibilityLabel(Text("This picture is covered"))
    }
    .accessibilityIdentifier("viewer.covered")
  }
}

private enum CoverStyleColor {
  static let fill = Color(white: 0.17)
}
