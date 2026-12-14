import CoreGraphics
import OPPhoneCore
import Testing

@testable import Cropwright

struct PictureCoverTests {
  private func box(
    _ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double, style: CoverStyle = .cover
  ) -> CoverBox {
    CoverBox(kind: .face, style: style, x1: x1, y1: y1, x2: x2, y2: y2)
  }

  @Test func aPictureNobodyHasDescribedIsCoveredWholeAndWithholdsItsClips() {
    #expect(PictureCover.unknown.coversWhole)
    #expect(PictureCover.unknown.coversAnything)
  }

  @Test func aPendingAnalysisCoversTheWholePictureEvenWithBoxes() {
    let pending = PictureCover.served(boxes: [box(0.1, 0.1, 0.2, 0.2)], pending: true)
    #expect(pending.coversWhole)
    #expect(pending.coversAnything)
  }

  @Test func aSettledPictureWithBoxesIsDrawnOverButShown() {
    let served = PictureCover.served(boxes: [box(0.1, 0.1, 0.2, 0.2)], pending: false)
    #expect(!served.coversWhole)
    #expect(served.coversAnything)
  }

  @Test func aSettledPictureWithNoBoxesIsAPlainPicture() {
    let plain = PictureCover.served(boxes: [], pending: false)
    #expect(!plain.coversWhole)
    #expect(!plain.coversAnything)
  }

  @Test func aWidePictureInATallFrameIsLetterboxedAndTheBoxFollowsThePicture() {
    // A 2:1 picture in a 100 x 200 frame is 100 x 50 and sits 75 down.
    let rects = PictureCover.rects(boxes: [box(0.5, 0, 1, 1)], aspect: 2, in: CGSize(width: 100, height: 200))
    #expect(rects == [CoverRect(left: 50, top: 75, width: 50, height: 50, blur: false)])
  }

  @Test func aTallPictureInAWideFrameIsPillarboxed() {
    // A 1:2 picture in a 200 x 100 frame is 50 x 100 and sits 75 across.
    let rects = PictureCover.rects(boxes: [box(0, 0.5, 1, 1)], aspect: 0.5, in: CGSize(width: 200, height: 100))
    #expect(rects == [CoverRect(left: 75, top: 50, width: 50, height: 50, blur: false)])
  }

  @Test func theBlurStyleIsBlurAndEveryOtherStyleIsOpaque() {
    let rects = PictureCover.rects(
      boxes: [box(0, 0, 0.5, 0.5, style: .blur), box(0.5, 0.5, 1, 1, style: .cover)], aspect: 1,
      in: CGSize(width: 100, height: 100))
    #expect(rects.map(\.blur) == [true, false])
  }

  @Test func aBoxOutsideTheFrameIsClippedToThePicture() {
    let rects = PictureCover.rects(boxes: [box(-0.5, 0.5, 0.5, 1.5)], aspect: 1, in: CGSize(width: 100, height: 100))
    #expect(rects == [CoverRect(left: 0, top: 50, width: 50, height: 50, blur: false)])
  }

  @Test func aPictureOfNoKnownShapeIsCoveredWholeOpaque() {
    for aspect in [0, -1, Double.nan, Double.infinity] {
      let rects = PictureCover.rects(
        boxes: [box(0.1, 0.1, 0.2, 0.2)], aspect: aspect, in: CGSize(width: 100, height: 80))
      #expect(rects == [CoverRect(left: 0, top: 0, width: 100, height: 80, blur: false)])
    }
  }

  @Test func aBoxThatEnclosesNothingIsCoveredWholeBecauseItCannotBePlaced() {
    let rects = PictureCover.rects(boxes: [box(0.5, 0.5, 0.5, 0.9)], aspect: 1, in: CGSize(width: 100, height: 100))
    #expect(rects == [CoverRect(left: 0, top: 0, width: 100, height: 100, blur: false)])
  }

  @Test func aWidePictureFillingASquareTileIsCroppedAtTheSidesAndTheBoxFollowsTheCrop() {
    // A 2:1 picture filling a 100 x 100 tile is 200 x 100 and starts 50 to the left of the tile.
    let tile = CGSize(width: 100, height: 100)
    let inside = PictureCover.rects(boxes: [box(0.25, 0, 0.75, 1)], aspect: 2, in: tile, fill: true)
    #expect(inside == [CoverRect(left: 0, top: 0, width: 100, height: 100, blur: false)])
    let cropped = PictureCover.rects(boxes: [box(0, 0, 0.25, 1)], aspect: 2, in: tile, fill: true)
    #expect(cropped == [CoverRect(left: -50, top: 0, width: 50, height: 100, blur: false)])
  }

  @Test func aTallPictureFillingASquareTileIsCroppedAtTheTopAndBottom() {
    // A 1:2 picture filling a 100 x 100 tile is 100 x 200 and starts 50 above the tile.
    let rects = PictureCover.rects(
      boxes: [box(0, 0.25, 1, 0.75)], aspect: 0.5, in: CGSize(width: 100, height: 100), fill: true)
    #expect(rects == [CoverRect(left: 0, top: 0, width: 100, height: 100, blur: false)])
  }
}
