import Foundation
import OPPhoneCore
import Testing
import UIKit

@testable import Cropwright

/// The loader asks the core's picture cache only for what the store still holds.
@Suite struct ImageLoaderTests {
  private struct Rig {
    let loader: ImageLoader
    let reader: FakeReader
    let pictures: FakePictures
  }

  private func rig(holding photos: [Photo]) -> Rig {
    let reader = FakeReader(photos)
    let pictures = FakePictures()
    return Rig(loader: ImageLoader(reader: reader, pictures: pictures), reader: reader, pictures: pictures)
  }

  @Test func aPhotoTheStoreHoldsIsFetchedOnceAndThenKeptInMemory() async {
    let rig = rig(holding: [samplePhoto("a")])
    let loader = rig.loader
    let pictures = rig.pictures
    guard case .image = await loader.image("a", kind: .thumbnail) else {
      Issue.record("the thumbnail was not loaded")
      return
    }
    guard case .image = await loader.image("a", kind: .thumbnail) else {
      Issue.record("the second request was not answered")
      return
    }
    #expect(pictures.requests == ["t:a"])
    #expect(loader.cached("a", .thumbnail) != nil)
  }

  @Test func aPhotoTheStoreNoLongerHoldsIsNeverRequested() async {
    let rig = rig(holding: [samplePhoto("a"), samplePhoto("b")])
    let loader = rig.loader
    let reader = rig.reader
    let pictures = rig.pictures
    reader.remove("b")
    guard case .gone = await loader.image("b", kind: .preview) else {
      Issue.record("a withdrawn photo was not reported gone")
      return
    }
    guard case .gone = await loader.image("zzz", kind: .thumbnail) else {
      Issue.record("an unknown photo was not reported gone")
      return
    }
    #expect(pictures.requests.isEmpty)
  }

  @Test func aPhotoWithdrawnAfterItWasShownIsForgottenInMemory() async {
    let rig = rig(holding: [samplePhoto("a")])
    let loader = rig.loader
    let reader = rig.reader
    let pictures = rig.pictures
    _ = await loader.image("a", kind: .thumbnail)
    reader.remove("a")
    await loader.forget(["a"], everything: false)
    #expect(loader.cached("a", .thumbnail) == nil)
    guard case .gone = await loader.image("a", kind: .thumbnail) else {
      Issue.record("the withdrawn photo was asked for again")
      return
    }
    #expect(pictures.requests == ["t:a"])
  }

  @Test func aTileThatLeftThePrefetchWindowBeforeItsTurnIsNotFetched() async {
    let ids = (0..<20).map { "p\($0)" }
    let rig = rig(holding: ids.map { samplePhoto($0) })
    let loader = rig.loader
    let pictures = rig.pictures
    pictures.hold()
    await loader.prefetch(ids)
    // Six fetches run at once; the rest wait their turn.
    #expect(await eventually { pictures.requests.count == 6 })
    await loader.prefetch(["p19"])
    pictures.release()
    #expect(await eventually { pictures.requests.contains("t:p19") })
    #expect(await eventually { pictures.requests.count == 7 })
    #expect(!pictures.requests.contains("t:p10"))
  }

  @Test func theThumbhashBecomesAnImage() {
    // The ThumbHash of the contract's example photo.
    let hash = "YJqGPQw7sFlslqhFafSE+Q6oJ1h2iHB2Rw=="
    #expect(PictureMaking.placeholder(hash) != nil)
    #expect(PictureMaking.placeholder(nil) == nil)
    #expect(PictureMaking.placeholder("not a thumbhash") == nil)
  }
}
