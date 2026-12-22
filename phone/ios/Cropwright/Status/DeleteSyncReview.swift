import Foundation
@preconcurrency import OPPhoneCore
import Observation
import SwiftUI

/// Delete sync, both ways, always asking: the photos the person deleted on this iPhone that the library still
/// holds (offered for the library's trash), and the photos the library deleted or trashed that are still on this
/// iPhone (offered for deletion here). Each list is offered only while its switch is on, and every act
/// waits for the person's confirmation; the core decides what is on each list.
@MainActor
@Observable
final class DeleteSyncController {
  enum Load: Equatable {
    case loading
    case loaded
    case failed(String)
  }

  /// A result line the person can read; `undo` is set after a trash and clears at the next act.
  struct Done: Equatable {
    let sentence: String
    let undoIds: [String]
  }

  private(set) var load: Load = .loading
  private(set) var deletedHere: [DeletedAsset] = []
  private(set) var deletedThere: [HeldAsset] = []
  private(set) var done: Done?
  private(set) var working = false

  private let backup: Backup
  private let phone: PhoneDeleter
  private let settings: DeviceSettings
  private let pause: @Sendable () async -> Void
  private let clock: @Sendable () -> Date

  init(parts: SpaceParts) {
    backup = parts.backup
    phone = PhoneDeleter(backup: parts.backup, scanner: parts.scanner, deleter: parts.deleter)
    settings = parts.settings
    pause = parts.pause
    clock = parts.clock
  }

  var defaults: UserDefaults { settings.defaults }
  var bytesThere: UInt64 { deletedThere.reduce(0) { $0 + $1.sizeBytes } }

  /// Reads the two lists from the core, each only while its switch is on.
  func refresh() async {
    load = .loading
    await pause()
    do {
      deletedHere = try settings.deleteSyncUp ? Self.all(readDeletedHere) : []
      deletedThere = try settings.deleteSyncDown ? Self.all(readDeletedThere) : []
      load = .loaded
    } catch {
      load = .failed(AppModel.sentence(for: error))
    }
  }

  static let page: UInt32 = 500

  private func readDeletedHere(after: String?) throws -> ([DeletedAsset], String?) {
    let page = try backup.deletedOnPhone(after: after, limit: Self.page)
    return (page.items, page.next)
  }

  private func readDeletedThere(after: String?) throws -> ([HeldAsset], String?) {
    let page = try backup.deletedOnServer(after: after, limit: Self.page)
    return (page.items, page.next)
  }

  /// Moves the originals the person deleted here to the library's trash.
  func trashOnServer() async {
    await act {
      let ids = try await backup.trashDeleted(localRefs: deletedHere.map(\.localRef), cancel: CancelToken())
      let words = String(localized: "Moved \(ids.count) photos to the library's trash.")
      deletedHere = []
      done = Done(sentence: words, undoIds: ids)
    }
  }

  /// The person keeps what they deleted here in the library: the core stops asking.
  func keepInLibrary() async {
    await act {
      _ = try backup.forget(localRefs: deletedHere.map(\.localRef))
      deletedHere = []
      done = nil
    }
  }

  /// Takes the photos back out of the library's trash.
  func undoTrash() async {
    guard let ids = done?.undoIds, !ids.isEmpty else { return }
    await act {
      let restored = try await backup.restoreOnServer(imageIds: ids, cancel: CancelToken())
      done = Done(sentence: String(localized: "Restored \(restored) photos in the library."), undoIds: [])
    }
  }

  /// Deletes what the library deleted from this iPhone (the system asks once more per batch); each batch is recorded
  /// and leaves the list as soon as it is gone.
  func deleteHere() async {
    await act {
      // Not proved first: the library erased its copy, which is why the person is asked.
      let result = try await phone.delete(deletedThere.map(\.localRef), proving: false) { batch in
        guard !batch.gone.isEmpty else { return }
        _ = try backup.phoneDeleted(localRefs: batch.gone, nowMs: LibraryScanner.milliseconds(clock()))
        let gone = Set(batch.gone)
        deletedThere.removeAll { gone.contains($0.localRef) }
      }
      let words =
        result.declined
        ? String(localized: "Deleted \(result.deleted.count) photos. You said no to the iOS question for the rest.")
        : String(localized: "Deleted \(result.deleted.count) photos from this iPhone.")
      done = Done(sentence: words, undoIds: [])
    }
  }

  /// The person keeps these photos on this iPhone and wants them backed up again.
  func backUpAgain() async {
    await act {
      _ = try backup.backUpAgain(localRefs: deletedThere.map(\.localRef))
      // A pass checks only what it exports in the same pass, so the requeued resources are asked about here.
      _ = try await backup.check(cancel: CancelToken())
      deletedThere = []
      done = nil
    }
  }

  private func act(_ work: () async throws -> Void) async {
    guard !working else { return }
    working = true
    defer { working = false }
    do {
      try await work()
    } catch {
      load = .failed(AppModel.sentence(for: error))
    }
  }

  /// Every page of a list.
  private static func all<Item>(_ read: (String?) throws -> ([Item], String?)) throws -> [Item] {
    var items: [Item] = []
    var after: String?
    repeat {
      let (page, next) = try read(after)
      items += page
      after = next
    } while after != nil
    return items
  }
}

/// The review of what the person deleted on one side that the other side still holds.
struct DeleteSyncReview: View {
  let controller: DeleteSyncController
  @State private var trashing = false
  @State private var deleting = false
  @AppStorage private var syncUp: Bool
  @AppStorage private var syncDown: Bool

  init(controller: DeleteSyncController) {
    self.controller = controller
    typealias Key = DeviceSettings.Key
    typealias Initial = DeviceSettings.Default
    _syncUp = AppStorage(wrappedValue: Initial.deleteSyncUp, Key.deleteSyncUp, store: controller.defaults)
    _syncDown = AppStorage(wrappedValue: Initial.deleteSyncDown, Key.deleteSyncDown, store: controller.defaults)
  }

  var body: some View {
    content
      .navigationTitle("Deleting")
      .task { await controller.refresh() }
      .onChange(of: syncUp) { Task { await controller.refresh() } }
      .onChange(of: syncDown) { Task { await controller.refresh() } }
  }

  @ViewBuilder private var content: some View {
    switch controller.load {
    case .loading:
      ProgressView("Reading what was deleted")
        .accessibilityIdentifier("deleting.loading")
    case .failed(let sentence):
      ContentUnavailableView {
        Label("Could not read the lists", systemImage: "exclamationmark.triangle")
      } description: {
        Text(verbatim: sentence).accessibilityIdentifier("deleting.error")
      } actions: {
        Button("Try again") { Task { await controller.refresh() } }
          .accessibilityIdentifier("deleting.again")
      }
    case .loaded:
      lists
    }
  }

  private var lists: some View {
    List {
      Section {
        Toggle("Deleting here deletes in the library", isOn: $syncUp)
          .accessibilityIdentifier("deleting.switch.up")
        Toggle("Deleting in the library offers deleting here", isOn: $syncDown)
          .accessibilityIdentifier("deleting.switch.down")
      } footer: {
        Text("Both are off until you switch them on. Each act asks first; the library's trash can be undone.")
      }
      if let done = controller.done {
        Section {
          Label {
            Text(verbatim: done.sentence)
          } icon: {
            Image(systemName: "checkmark.circle").accessibilityHidden(true)
          }
          .accessibilityIdentifier("deleting.done")
          if !done.undoIds.isEmpty {
            Button("Undo") { Task { await controller.undoTrash() } }
              .accessibilityIdentifier("deleting.undo")
          }
        }
      }
      if !controller.deletedHere.isEmpty { deletedHereSection }
      if !controller.deletedThere.isEmpty { deletedThereSection }
      if controller.deletedHere.isEmpty && controller.deletedThere.isEmpty && controller.done == nil {
        Section {
          Label(nothingWords, systemImage: "checkmark.circle")
            .accessibilityIdentifier("deleting.empty")
        }
      }
    }
    .disabled(controller.working)
    .confirmationDialog(
      "Move these \(controller.deletedHere.count) photos to the server's trash too?", isPresented: $trashing,
      titleVisibility: .visible
    ) {
      Button("Move \(controller.deletedHere.count) photos to the trash", role: .destructive) {
        Task { await controller.trashOnServer() }
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text("The trash can be undone. Nothing is erased from the library.")
    }
    .confirmationDialog(
      "Delete \(controller.deletedThere.count) photos from this iPhone", isPresented: $deleting,
      titleVisibility: .visible
    ) {
      Button("Delete \(controller.deletedThere.count) photos", role: .destructive) {
        Task { await controller.deleteHere() }
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        """
        \(SpaceWords.size(controller.bytesThere)) is freed. \
        iOS asks you once more and keeps them in Recently Deleted for 30 days.
        """)
    }
  }

  private var nothingWords: String {
    syncUp || syncDown
      ? String(localized: "Nothing to review. Photos deleted on one side show here until you decide.")
      : String(localized: "Switch one on to be asked about photos deleted on one side.")
  }

  private var deletedHereSection: some View {
    let count = controller.deletedHere.count
    return Section {
      Button(role: .destructive) {
        trashing = true
      } label: {
        Label("Move \(count) photos to the library's trash", systemImage: "trash")
      }
      .accessibilityIdentifier("deleting.trash")
      Button("Keep them in the library") { Task { await controller.keepInLibrary() } }
        .accessibilityIdentifier("deleting.keepLibrary")
    } header: {
      Text("Deleted on this iPhone")
    } footer: {
      Text("\(count) photos you deleted here are still in the library.")
    }
  }

  private var deletedThereSection: some View {
    let count = controller.deletedThere.count
    let size = SpaceWords.size(controller.bytesThere)
    return Section {
      Button(role: .destructive) {
        deleting = true
      } label: {
        Label("Delete \(count) photos from this iPhone", systemImage: "trash")
      }
      .accessibilityIdentifier("deleting.delete")
      Button("Keep on this iPhone and back up again") { Task { await controller.backUpAgain() } }
        .accessibilityIdentifier("deleting.keepPhone")
    } header: {
      Text("Deleted in the library")
    } footer: {
      Text("Deleted or trashed in the library and still on this iPhone: \(count), \(size).")
    }
  }
}
