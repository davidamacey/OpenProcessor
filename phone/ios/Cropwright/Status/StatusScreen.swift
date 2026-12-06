import SwiftUI

/// The Backup tab's status card: when the last backup finished, what the server says of this iPhone (its own
/// words), the last error as it was served, and how much space freeing up has given back. The counts of
/// backed-up, waiting and failing photos are the list below it.
struct StatusCard: View {
  let controller: BackupController
  let space: SpaceController?

  var body: some View {
    Section {
      if let reason = controller.reason {
        Label(reason.words, systemImage: reason.symbol)
          .accessibilityIdentifier(reason == .paused ? "backup.paused" : "status.reason")
      }
      LabeledContent("Last backup", value: lastBackupWords)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("status.last")
      if let label = controller.tracker.stateLabel {
        LabeledContent("The server says", value: label)
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("status.server")
      }
      if let sentence = controller.tracker.lastError {
        Label {
          Text(verbatim: sentence)
        } icon: {
          Image(systemName: "exclamationmark.triangle").accessibilityHidden(true)
        }
        .foregroundStyle(.red)
        .accessibilityIdentifier("status.error")
      }
      if let space, space.log.count > 0 {
        LabeledContent("Freed so far", value: SpaceWords.size(space.log.bytes))
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("status.freed")
      }
    } header: {
      Text("Status")
    }
  }

  private var lastBackupWords: String {
    guard let date = controller.tracker.lastBackup else { return String(localized: "Not yet") }
    return date.formatted(.relative(presentation: .named))
  }
}

/// The two ways into the space and deleting screens, from the Backup tab.
struct SpaceLinks: View {
  let space: SpaceController
  let sync: DeleteSyncController

  var body: some View {
    Section {
      NavigationLink {
        FreeUpSpaceScreen(controller: space)
      } label: {
        Label("Free up space", systemImage: "externaldrive.badge.minus")
      }
      .accessibilityIdentifier("space.link")
      NavigationLink {
        DeleteSyncReview(controller: sync)
      } label: {
        Label("Deleting", systemImage: "trash")
      }
      .accessibilityIdentifier("deleting.link")
    }
  }
}
