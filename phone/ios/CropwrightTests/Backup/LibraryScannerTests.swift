import Foundation
@preconcurrency import OPPhoneCore
import Photos
import Testing

@testable import Cropwright

/// Access and listing: which PhotoKit resources the backup keeps, how an asset becomes the core's
/// resources, and what reaches the core's list.
@MainActor
@Suite struct LibraryScannerTests {
  @Test func photoKitResourceTypesMapToTheKindsKept() {
    #expect(ResourceKind(photoKit: .photo) == .photo)
    #expect(ResourceKind(photoKit: .video) == .video)
    #expect(ResourceKind(photoKit: .pairedVideo) == .pairedVideo)
    #expect(ResourceKind(photoKit: .fullSizePhoto) == .fullSizePhoto)
    #expect(ResourceKind(photoKit: .fullSizeVideo) == .fullSizeVideo)
    #expect(ResourceKind(photoKit: .adjustmentData) == .adjustmentData)
    #expect(ResourceKind(photoKit: .alternatePhoto) == .alternatePhoto)
    #expect(ResourceKind(photoKit: .fullSizePairedVideo) == nil)
    #expect(ResourceKind(photoKit: .adjustmentBasePhoto) == nil)
    #expect(ResourceKind(photoKit: .photoProxy) == nil)
  }

  @Test func aLivePhotoListsItsStillAndItsClipUnderOneHashedReference() {
    let resources = LibraryScanner.resources(of: .live("ABC-123/L0/001"))
    #expect(resources.map(\.kind) == [.photo, .pairedVideo])
    let refs = Set(resources.map(\.localRef))
    #expect(refs.count == 1)
    let ref = refs.first ?? ""
    #expect(ref.count == 64)
    #expect(!ref.contains("ABC"))
    #expect(ref == LibraryScanner.localRef(of: "ABC-123/L0/001"))
    #expect(resources.allSatisfy { $0.size == nil })
  }

  @Test func eachResourceCarriesTheNamePhotoKitGivesIt() {
    var asset = LibraryAsset.live("NAMED/L0/001")
    asset.names = [.photo: "IMG_0042.HEIC", .pairedVideo: ""]
    let resources = LibraryScanner.resources(of: asset)
    #expect(resources.map(\.originalName) == ["IMG_0042.HEIC", nil], "an empty name is no name")
    #expect(LibraryScanner.resources(of: .still("PLAIN/L0/001")).map(\.originalName) == [nil])
  }

  @Test func anEditedPhotoListsTheOriginalTheEditAndTheRecipeOnce() {
    var asset = LibraryAsset.edited("EDIT-1/L0/001")
    asset = LibraryAsset(
      identifier: asset.identifier, created: asset.created, modified: asset.modified, kinds: asset.kinds + [.photo])
    let resources = LibraryScanner.resources(of: asset)
    #expect(resources.map(\.kind) == [.photo, .fullSizePhoto, .adjustmentData])
    #expect(resources.allSatisfy { $0.modifiedMs == LibraryScanner.milliseconds(asset.modified) })
  }

  @Test func aPassListsTheScopeIntoTheCore() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .live("B/L0/001")])
    await rig.runWithoutUploading()
    #expect(rig.controller.phase == .finished)
    let listed = try rig.listed()
    #expect(listed.count == 3)
    let refs = [LibraryScanner.localRef(of: "A/L0/001"), LibraryScanner.localRef(of: "B/L0/001")]
    #expect(Set(listed.map(\.localRef)) == Set(refs))
  }

  @Test func withoutAccessNothingIsListed() async throws {
    let rig = try BackupRig([.still("A/L0/001")], access: .denied)
    await rig.runWithoutUploading()
    #expect(rig.controller.phase == .idle)
    #expect(rig.controller.access == .denied)
    #expect(try rig.listed().isEmpty)
  }

  @Test func limitedAccessStillBacksUpThePhotosItSees() async throws {
    let rig = try BackupRig([.still("A/L0/001")], access: .limited)
    await rig.runWithoutUploading()
    #expect(rig.controller.phase == .finished)
    #expect(try rig.listed().count == 1)
  }
}
