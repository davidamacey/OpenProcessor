import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// What to back up: the chosen albums are kept beside the core's store, a new choice makes the next
/// pass list the whole new scope, and an album scope lists only its members.
@MainActor
@Suite struct AlbumPickerTests {
  @Test func theChoiceIsKeptAndEverythingLeavesNoFile() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let store = ScopeStore(folder: folder)
    #expect(store.load() == .everything)
    store.save(.albums(["album-1", "album-2"]))
    #expect(store.load() == .albums(["album-1", "album-2"]))
    store.save(.everything)
    #expect(store.load() == .everything)
    #expect(!FileManager.default.fileExists(atPath: store.file.path))
  }

  @Test func anAlbumScopeListsOnlyItsMembersAndRescansOnChange() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.library.putInAlbum("trips", ["B/L0/001"])
    await rig.runWithoutUploading()
    #expect(rig.library.scopeReads == 1)
    rig.controller.choose(.albums(["trips"]))
    #expect(rig.controller.scope == .albums(["trips"]))
    // A new scope forgets the token: the next pass reads the whole new scope.
    if case .changes = rig.history.read() { Issue.record("the token survived the new scope") }

    let other = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    other.library.putInAlbum("trips", ["B/L0/001"])
    other.controller.choose(.albums(["trips"]))
    await other.runWithoutUploading()
    #expect(Set(try other.listed().map(\.localRef)) == [LibraryScanner.localRef(of: "B/L0/001")])
  }

  @Test func narrowingTheScopeDropsTheQueuedUploadsOutsideIt() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.library.putInAlbum("trips", ["B/L0/001"])
    await rig.runWithoutUploading()
    #expect(Set(try rig.queued().map(\.localRef)).count == 2)

    rig.controller.choose(.albums(["trips"]))
    await rig.runWithoutUploading()
    #expect(try rig.queued().map(\.localRef) == [LibraryScanner.localRef(of: "B/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.map(\.localRef) == [LibraryScanner.localRef(of: "B/L0/001")])
  }

  @Test func wideningTheScopeAgainListsWhatWasDropped() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.library.putInAlbum("trips", ["B/L0/001"])
    rig.controller.choose(.albums(["trips"]))
    await rig.runWithoutUploading()
    rig.controller.choose(.everything)
    await rig.runWithoutUploading()
    #expect(Set(try rig.queued().map(\.localRef)).count == 2)
  }

  @Test func thePickerListsThePersonsAlbums() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.library.putInAlbum("trips", ["A/L0/001"])
    let albums = await rig.controller.albums()
    #expect(albums == [LibraryAlbum(id: "trips", title: "trips", count: 1)])
  }
}
