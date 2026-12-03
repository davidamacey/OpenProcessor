import Foundation
import OPPhoneCore
import Testing
import UIKit

@testable import Cropwright

/// The loader asks the core's picture cache only for what the store still holds.
@Suite struct ImageLoaderTests {
  private func loader(holding photos: [Photo]) -> (ImageLoader, FakeReader, FakePictures) {
    let reader = FakeReader(photos)
    let pictures = FakePictures()
    return (ImageLoader(reader: reader, pictures: pictures), reader, pictures)
  }

  @Test func aPhotoTheStoreHoldsIsFetchedOnceAndThenKeptInMemory() async {
    let (loader, _, pictures) = loader(holding: [samplePhoto("a")])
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
    let (loader, reader, pictures) = loader(holding: [samplePhoto("a"), samplePhoto("b")])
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
    let (loader, reader, pictures) = loader(holding: [samplePhoto("a")])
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
    let (loader, _, pictures) = loader(holding: ids.map { samplePhoto($0) })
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
