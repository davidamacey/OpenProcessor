@preconcurrency import OPPhoneCore
import SwiftUI
import UIKit

/// What the Backup tab shows, from the access, the pass and whether the counts are held.
enum BackupContent: Equatable {
  case access
  /// The counts have not been read yet, or the first listing is under way.
  case loading
  /// No counts are held, so there is no list to show: why, with a way to try again.
  case unavailable(String?)
  case empty
  /// The counts, with the sentence of a pass that failed.
  case list(failure: String?)

  /// `refused`: the server refused this iPhone's key; `paused`: the person paused the backup. The status card above the
  /// list says either, and the list has the way out, so neither shows the empty page.
  static func of(
    canRead: Bool, phase: BackupController.Phase, status: BackupStatus?, statusRead: Bool, refused: Bool = false,
    paused: Bool = false
  ) -> BackupContent {
    guard canRead else { return .access }
    let failure: String? = if case .failed(let sentence) = phase { sentence } else { nil }
    if let status, !(status.isEmpty && phase == .running) {
      return status.isEmpty && failure == nil && !refused && !paused ? .empty : .list(failure: failure)
    }
    if let failure { return .unavailable(failure) }
    return statusRead && phase != .running ? .unavailable(nil) : .loading
  }
}

/// The Backup tab: what is backed up, waiting and failing (the core's counts and its failures with their
/// served sentences), what to back up, and Back up now. Its states are `BackupContent`'s; a pass that
/// failed keeps the counts and lists on screen under its sentence.
struct BackupScreen: View {
  let controller: BackupController
  @Environment(AppModel.self) private var model
  @State private var statusRead = false

  var body: some View {
    content
      .navigationTitle("Backup")
      .task {
        controller.refreshStatus()
        statusRead = true
      }
  }

  private var shown: BackupContent {
    .of(
      canRead: controller.access.canRead, phase: controller.phase, status: controller.status, statusRead: statusRead,
      refused: model.refusesKey(of: controller), paused: controller.isPaused)
  }

  @ViewBuilder private var content: some View {
    switch shown {
    case .access:
      AccessNeeded(controller: controller)
    case .loading:
      ProgressView("Reading this iPhone's photos")
        .accessibilityIdentifier("backup.loading")
    case .unavailable(let sentence):
      ContentUnavailableView {
        Label("Backup stopped", systemImage: "exclamationmark.icloud")
      } description: {
        Text(verbatim: sentence ?? String(localized: "This iPhone's backup list could not be read."))
          .accessibilityIdentifier("backup.error")
      } actions: {
        if sentence == nil {
          Button("Try again") { controller.refreshStatus() }
            .accessibilityIdentifier("backup.retry")
        } else {
          BackUpNowButton(controller: controller)
        }
      }
    case .empty:
      ContentUnavailableView {
        Label("Nothing to back up yet", systemImage: "photo.on.rectangle")
      } description: {
        Text("New photos and videos on this iPhone are backed up as they arrive.")
          .accessibilityIdentifier("backup.empty")
      } actions: {
        BackUpNowButton(controller: controller)
        NavigationLink("Choose what to back up") { AlbumPicker(controller: controller) }
          .accessibilityIdentifier("backup.scope")
        if let sync = BackupCenter.shared.sync {
          NavigationLink("Deleting") { DeleteSyncReview(controller: sync) }
            .accessibilityIdentifier("deleting.link")
        }
      }
    case .list(let failure):
      if let status = controller.status {
        BackupStatusList(controller: controller, status: status, failure: failure)
      }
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

/// The full state: the counts, the scope, the failures and Back up now; a failed pass's sentence and Back up
/// now sit above them.
private struct BackupStatusList: View {
  let controller: BackupController
  let status: BackupStatus
  let failure: String?
  private let center = BackupCenter.shared

  var body: some View {
    List {
      if let failure {
        Section("Backup stopped") {
          Label {
            Text(verbatim: failure).accessibilityIdentifier("backup.error")
          } icon: {
            Image(systemName: "exclamationmark.icloud").accessibilityHidden(true)
          }
          .foregroundStyle(.red)
          BackUpNowButton(controller: controller)
        }
      }
      StatusCard(controller: controller, space: center.space, shownAbove: failure)
      Section {
        if let left = controller.left, let words = BackupWords.left(left, of: status) {
          Text(verbatim: words)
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
        if failure == nil { BackUpNowButton(controller: controller) }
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
  var isEmpty: Bool { backedUp + onServer + waiting + failed == 0 }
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

  /// When the file is tried again; nil when it is due now.
  static func nextTry(of failure: BackupFailure, now: Date) -> String? {
    let next = Date(timeIntervalSince1970: TimeInterval(failure.retryAt))
    guard next > now else { return nil }
    return String(localized: "Tries again at \(next.formatted(date: .abbreviated, time: .shortened))")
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
      // Not a Label: in a list row its icon takes the accent colour, which is the button's own background.
      HStack {
        Image(systemName: "arrow.clockwise.icloud").accessibilityHidden(true)
        Text("Back up now")
      }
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
