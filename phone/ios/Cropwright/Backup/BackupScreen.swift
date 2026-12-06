@preconcurrency import OPPhoneCore
import SwiftUI
import UIKit

/// The Backup tab: what is backed up, waiting and failing (the core's counts and its failures with their
/// served sentences), what to back up, and Back up now. Its four states: loading (the first pass has not
/// told yet), empty (no access to the photos, or nothing to back up), failed (the pass's sentence) and
/// full.
struct BackupScreen: View {
  let controller: BackupController

  var body: some View {
    content
      .navigationTitle("Backup")
      .task { controller.refreshStatus() }
  }

  @ViewBuilder private var content: some View {
    if !controller.access.canRead {
      AccessNeeded(controller: controller)
    } else if case .failed(let sentence) = controller.phase {
      ContentUnavailableView {
        Label("Backup stopped", systemImage: "exclamationmark.icloud")
      } description: {
        Text(verbatim: sentence).accessibilityIdentifier("backup.error")
      } actions: {
        BackUpNowButton(controller: controller)
      }
    } else if let status = controller.status, !(status.isEmpty && controller.phase == .running) {
      if status.isEmpty {
        ContentUnavailableView {
          Label("Nothing to back up yet", systemImage: "photo.on.rectangle")
        } description: {
          Text("New photos and videos on this iPhone are backed up as they arrive.")
            .accessibilityIdentifier("backup.empty")
        } actions: {
          NavigationLink("Choose what to back up") { AlbumPicker(controller: controller) }
            .accessibilityIdentifier("backup.scope")
          if let sync = BackupCenter.shared.sync {
            NavigationLink("Deleting") { DeleteSyncReview(controller: sync) }
              .accessibilityIdentifier("deleting.link")
          }
        }
      } else {
        BackupStatusList(controller: controller, status: status)
      }
    } else {
      ProgressView("Reading this iPhone's photos")
        .accessibilityIdentifier("backup.loading")
    }
  }
}

/// No access yet (one next step: ask), or access refused (one next step: the Settings app).
private struct AccessNeeded: View {
  let controller: BackupController
  @Environment(\.openURL) private var openURL

  var body: some View {
    ContentUnavailableView {
      Label("Allow access to your photos", systemImage: "photo.badge.exclamationmark")
    } description: {
      Text("Cropwright backs up your photos and videos, unchanged, to your own server.")
        .accessibilityIdentifier("backup.empty")
    } actions: {
      if controller.access == .undetermined {
        Button("Allow access") {
          Task {
            await controller.requestAccess()
            await controller.run(.appOpen)
          }
        }
        .buttonStyle(.borderedProminent)
        .accessibilityIdentifier("backup.allow")
      } else {
        Button("Open Settings") {
          if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
        }
        .buttonStyle(.borderedProminent)
        .accessibilityIdentifier("backup.settings")
      }
    }
  }
}

/// The full state: the counts, the scope, the failures and Back up now.
private struct BackupStatusList: View {
  let controller: BackupController
  let status: BackupStatus
  private let center = BackupCenter.shared

  var body: some View {
    List {
      StatusCard(controller: controller, space: center.space)
      Section {
        if let left = controller.left {
          Text(verbatim: BackupWords.left(count: left.count, bytes: left.bytes, unsized: left.unsizedCount))
            .accessibilityIdentifier("backup.left")
        }
        countRow("Backed up", status.backedUp, symbol: "checkmark.icloud", id: "backup.count.backedUp")
        NavigationLink {
          LeftToBackUpList(controller: controller)
        } label: {
          countRow("Waiting", status.waiting, symbol: "clock", id: "backup.count.waiting")
        }
        NavigationLink {
          FailedList(controller: controller)
        } label: {
          countRow("Failed", status.failed, symbol: "exclamationmark.triangle", id: "backup.count.failed")
        }
        if controller.phase == .running {
          HStack {
            ProgressView()
            Text("Backing up")
          }
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("backup.running")
        }
      } header: {
        Text("This iPhone")
      }
      Section {
        NavigationLink {
          AlbumPicker(controller: controller)
        } label: {
          LabeledContent("Back up", value: scopeWords)
        }
        .accessibilityIdentifier("backup.scope")
        if controller.access == .limited {
          Text("Cropwright can read only the photos you chose. Allow full access in Settings to back up all of them.")
            .font(.footnote)
            .accessibilityIdentifier("backup.limited")
        }
      }
      if let space = center.space, let sync = center.sync { SpaceLinks(space: space, sync: sync) }
      Section {
        BackUpNowButton(controller: controller)
        PauseBackupButton(controller: controller)
      } footer: {
        Text("iOS decides when backup runs in the background. Open the app or press Back up now to back up at once.")
      }
    }
  }

  private var scopeWords: String {
    switch controller.scope {
    case .everything: return String(localized: "All photos")
    case .albums(let albums): return String(localized: "Albums chosen: \(albums.count)")
    }
  }

  private func countRow(_ title: LocalizedStringKey, _ value: UInt64, symbol: String, id: String) -> some View {
    LabeledContent {
      Text(value, format: .number)
    } label: {
      Label(title, systemImage: symbol)
    }
    .accessibilityElement(children: .combine)
    .accessibilityIdentifier(id)
  }
}

extension BackupStatus {
  /// Nothing listed yet: nothing backed up, waiting or failing.
  fileprivate var isEmpty: Bool { backedUp + waiting + failed == 0 }
}

/// The words of a failure: the sentence the core holds (the server's for a refusal, this app's for an
/// export), or this app's words for the two codes that carry none.
enum FailureWords {
  static func sentence(of failure: BackupFailure) -> String {
    if let sentence = failure.sentence { return sentence }
    switch failure.code {
    case "offline": return String(localized: "The server could not be reached. It is tried again later.")
    default: return String(localized: "The server could not take the file. It is tried again later.")
    }
  }
}

/// Starts a pass now; on iOS 26 and later it goes on with the system's progress when the app is left. A
/// backup that would send a lot asks first, with the count, so a stray tap does not upload a library.
private struct BackUpNowButton: View {
  let controller: BackupController
  @State private var asking = false
  @State private var pending = 0

  var body: some View {
    Button {
      Task { await tapped() }
    } label: {
      Label("Back up now", systemImage: "arrow.clockwise.icloud")
    }
    .buttonStyle(.borderedProminent)
    .disabled(controller.phase == .running || controller.isPaused)
    .accessibilityIdentifier("backup.now")
    .confirmationDialog("Back up \(pending) photos and videos?", isPresented: $asking, titleVisibility: .visible) {
      Button("Back up \(pending)") { BackUpNow.start(controller) }
        .accessibilityIdentifier("backup.now.confirm")
      Button("Cancel", role: .cancel) {}
        .accessibilityIdentifier("backup.now.cancel")
    } message: {
      Text("They are sent to your server over the network you allowed. You can pause the backup at any time.")
    }
  }

  private func tapped() async {
    pending = await controller.pendingEstimate()
    if BackupController.needsConfirmation(pending: pending) {
      asking = true
    } else {
      BackUpNow.start(controller)
    }
  }
}

/// Pauses the backup, or resumes it from the queue where it stopped.
private struct PauseBackupButton: View {
  let controller: BackupController

  var body: some View {
    if controller.isPaused {
      Button {
        controller.resume()
        BackUpNow.start(controller)
      } label: {
        Label("Resume backup", systemImage: "play.circle")
      }
      .accessibilityIdentifier("backup.resume")
    } else {
      Button {
        Task { await controller.pause() }
      } label: {
        Label("Pause backup", systemImage: "pause.circle")
      }
      .accessibilityIdentifier("backup.pause")
    }
  }
}
