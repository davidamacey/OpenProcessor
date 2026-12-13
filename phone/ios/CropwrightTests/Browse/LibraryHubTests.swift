import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// A hub over the core's stub server in a folder of its own.
@MainActor
final class HubRig {
  static let photoId = "3fa85f6457174562b3fc2c963f66afa6"

  let core: Core
  let hub: LibraryHub
  private let folder: URL

  init(_ scenario: StubScenario = .full, reader: LibraryReading? = nil) throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    core = try Core.openStub(
      dataDir: folder.appendingPathComponent("data").path, cacheDir: folder.appendingPathComponent("cache").path,
      deviceId: "test-device", scenario: scenario)
    hub = LibraryHub(core: core, reader: reader)
  }

  deinit { try? FileManager.default.removeItem(at: folder) }
}

@MainActor
private final class Counter {
  var count = 0
}

@MainActor
@Suite struct LibraryHubTests {
  @Test func aReadOfTheFeedFillsTheStoreAndTheTimelineShowsIt() async throws {
    let rig = try HubRig()
    #expect(rig.hub.state(isEmpty: true) == .loading)
    await rig.hub.refresh()
    #expect(rig.hub.syncState == .idle)
    let model = GridModel(source: TimelineSource(reader: rig.hub.reader, locale: Locale(identifier: "en_US")))
    model.reload()
    #expect(model.sections.map(\.title) == ["June 2019"])
    #expect(model.orderedIds == [HubRig.photoId])
    #expect(rig.hub.state(isEmpty: model.isEmpty) == .full)
  }

  @Test func aReadAskedForWhileOneRunsReadsOnceMore() async throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: folder) }
    let core = try Core.openStub(
      dataDir: folder.appendingPathComponent("data").path, cacheDir: folder.appendingPathComponent("cache").path,
      deviceId: "test-device", scenario: .full)
    let reads = Counter()
    var hub: LibraryHub?
    hub = LibraryHub(
      core: core,
      pause: { @MainActor in
        reads.count += 1
        // The first read is under way when a backup pass ends and asks for another.
        if reads.count == 1 { await hub?.refresh() }
      })
    await hub?.refresh()
    #expect(reads.count == 2, "the asked read ran after the one under way")
    #expect(hub?.syncState == .idle)
    await hub?.refresh()
    #expect(reads.count == 3, "nothing asked meanwhile: one read")
  }

  @Test func anEmptyLibraryIsEmptyOnceTheFeedWasRead() async throws {
    let rig = try HubRig(.empty)
    await rig.hub.refresh()
    #expect(rig.hub.state(isEmpty: true) == .empty)
  }

  @Test func aRefusedReadSaysWhyInTheServedWords() async throws {
    let rig = try HubRig(.refusing)
    await rig.hub.refresh()
    guard case .failed(let sentence) = rig.hub.syncState else {
      Issue.record("the refusal was not reported")
      return
    }
    #expect(!sentence.isEmpty)
    #expect(rig.hub.state(isEmpty: true) == .failed(sentence))
    #expect(rig.hub.syncNote == sentence)
  }

  @Test func anOfflineReadSaysItInTheAppsOwnSentence() async throws {
    let rig = try HubRig(.offline)
    await rig.hub.refresh()
    #expect(
      rig.hub.syncState
        == .failed(String(localized: "You are offline. Photos you opened before are still here.")))
  }

  @Test func theCoreTellsTheHubWhenAFavouriteChanges() async throws {
    let rig = try HubRig()
    await rig.hub.refresh()
    #expect(await eventually { rig.hub.version > 0 })
    let before = rig.hub.version
    let changed = try await rig.hub.browse.setFavourite(
      imageId: HubRig.photoId, favourite: true, cancel: CancelToken())
    #expect(changed.favourite)
    #expect(await eventually { rig.hub.version > before })
    #expect(try rig.hub.reader.favouritesPage(after: nil, limit: 10).photos.map(\.imageId) == [HubRig.photoId])
  }

  @Test func whenTheCoreForgetsTheLibraryTheHubHearsOfItAndHoldsNothing() async throws {
    let rig = try HubRig()
    await rig.hub.refresh()
    #expect(await eventually { rig.hub.version > 0 })
    let before = rig.hub.version
    await rig.hub.withdrawEverything()
    #expect(await eventually { rig.hub.version > before })
    #expect(!rig.hub.holdsPhoto(HubRig.photoId))
  }
}

@MainActor
@Suite struct ViewerModelTests {
  private func viewer(_ ids: [String], start: String, reader: FakeReader) throws -> (ViewerModel, HubRig) {
    let rig = try HubRig(reader: reader)
    return (ViewerModel(hub: rig.hub, ids: ids, start: start), rig)
  }

  @Test func aPhotoTheStoreDroppedLeavesTheViewerAndTheNextOneShows() throws {
    let reader = FakeReader(["a", "b", "c"].map { samplePhoto($0) })
    let (model, rig) = try viewer(["a", "b", "c"], start: "b", reader: reader)
    withExtendedLifetime(rig) {
      reader.remove("b")
      model.revalidate()
      #expect(model.ids == ["a", "c"])
      #expect(model.current == "c")
      #expect(model.photo?.imageId == "c")
    }
  }

  @Test func theLastPhotoGoingLeavesNothingToShow() throws {
    let reader = FakeReader([samplePhoto("a")])
    let (model, rig) = try viewer(["a"], start: "a", reader: reader)
    withExtendedLifetime(rig) {
      reader.remove("a")
      model.revalidate()
      #expect(model.isEmpty)
      #expect(model.current == nil)
    }
  }

  @Test func theShowingPhotoIsReadAgainWhenItChanges() throws {
    let reader = FakeReader([samplePhoto("a")])
    let (model, rig) = try viewer(["a"], start: "a", reader: reader)
    withExtendedLifetime(rig) {
      #expect(model.photo?.favourite == false)
      reader.replace(samplePhoto("a", favourite: true))
      model.revalidate()
      #expect(model.photo?.favourite == true)
    }
  }

  @Test func aReadThatFailsDropsNothing() throws {
    let reader = FakeReader([samplePhoto("a"), samplePhoto("b")])
    let (model, rig) = try viewer(["a", "b"], start: "a", reader: reader)
    withExtendedLifetime(rig) {
      reader.failing = true
      model.revalidate()
      #expect(model.ids == ["a", "b"])
    }
  }
}
