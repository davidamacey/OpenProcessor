import Testing

@testable import Cropwright

/// The question before a new choice is backed up: how many and how big, never a guessed size.
@Suite struct ScopeEstimateTests {
  @Test func theWordsGiveTheCountAndTheSize() {
    #expect(ScopeEstimate(items: 43, bytes: 1_200_000_000, unsized: 0).words == "43 items \u{00B7} about 1.2 GB")
    #expect(ScopeEstimate(items: 1, bytes: 2_400_000, unsized: 0).words.hasPrefix("1 item \u{00B7} about"))
  }

  @Test func aSizePhotoKitDoesNotGiveIsSaidSoAndNotGuessed() {
    let some = ScopeEstimate(items: 43, bytes: 1_200_000_000, unsized: 5).words
    #expect(some == "43 items \u{00B7} at least 1.2 GB, size unknown for some")
    #expect(ScopeEstimate(items: 43, bytes: 0, unsized: 43).words == "43 items \u{00B7} size unknown")
    #expect(ScopeEstimate(items: 0, bytes: 0, unsized: 0).words == "Nothing to back up in this choice")
  }

  @MainActor
  @Test func theScannerSumsTheSizesOfTheScopeAndCountsWhatHasNone() async {
    let day = LibraryAsset.day
    let library = FakeLibrary([
      LibraryAsset(
        identifier: "A/L0/001", created: day, modified: day, kinds: [.photo, .pairedVideo],
        sizes: [.photo: 3_000_000]),
      LibraryAsset(identifier: "B/L0/001", created: day, modified: day, kinds: [.photo], sizes: [.photo: 1_000_000]),
      LibraryAsset(identifier: "C/L0/001", created: day, modified: day, kinds: [.photo]),
    ])
    library.putInAlbum("trips", ["A/L0/001", "B/L0/001"])
    let scanner = LibraryScanner(reader: library)
    let trips = await scanner.estimate(in: .albums(["trips"]))
    #expect((trips.items, trips.bytes, trips.unsized) == (2, 4_000_000, 1), "the clip has no size")
    let everything = await scanner.estimate(in: .everything)
    #expect((everything.items, everything.bytes, everything.unsized) == (3, 4_000_000, 2))
  }
}
