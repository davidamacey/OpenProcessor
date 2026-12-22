import SwiftUI

/// The Backup tab's status card: when the last backup finished, what the server says of this iPhone (its own
/// words), the last error as it was served, how much space freeing up has given back, and Connect again when the
/// server no longer takes this iPhone's key. The counts of
/// backed-up, waiting and failing photos are the list below it.
struct StatusCard: View {
  @Environment(AppModel.self) private var model
  let controller: BackupController
  let space: SpaceController?
  /// A sentence the screen already shows above the card; the card does not say it again.
  var shownAbove: String?

  /// The server refused this iPhone's key; in stub mode `-stub-key revoked` stands for that.
  private var refusedKey: Bool { controller.needsReconnect || model.environment.stub?.keyRevoked == true }

  var body: some View {
    Section {
      if refusedKey {
        Label(
          "Your server no longer accepts this iPhone. Connect again to go on backing up.",
          systemImage: "person.crop.circle.badge.exclamationmark"
        )
        .foregroundStyle(.red)
        Button("Connect again") { Task { await model.reconnect() } }
          .accessibilityIdentifier("backup.reconnect")
      }
      if let activity = controller.activity {
        ActivityRow(activity: activity)
      }
      if let reason = controller.reason {
        Label(reason.words, systemImage: reason.symbol)
          .accessibilityIdentifier(reason == .paused ? "backup.paused" : "status.reason")
      }
      if let status = controller.status, status.onServer > 0 {
        Label(BackupWords.onServer(count: status.onServer), systemImage: "gearshape.2")
          .accessibilityIdentifier("status.processing")
      }
      if let held = controller.serverProcessing.reason {
        Label {
          Text(verbatim: held)
        } icon: {
          Image(systemName: "exclamationmark.circle").accessibilityHidden(true)
        }
        .font(.footnote)
        .accessibilityIdentifier("status.processingReason")
      }
      LabeledContent("Last backup") {
        LastBackupTime(date: controller.tracker.lastBackup)
      }
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("status.last")
      if let label = controller.tracker.stateLabel {
        LabeledContent("The server says", value: label)
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("status.server")
      }
      if let sentence = controller.tracker.lastError, sentence != shownAbove {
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
}

/// What the backup is doing now: the stage, or "Backing up N of M" with a bar that fills as the files end.
private struct ActivityRow: View {
  let activity: BackupActivity

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack {
        ProgressView()
        Text(verbatim: activity.words)
      }
      if let fraction = activity.fraction {
        ProgressView(value: fraction).accessibilityHidden(true)
      }
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(activity.words)
    .accessibilityIdentifier("backup.activity")
  }
}

/// When the last backup ended, kept current as the screen stays open ("2 minutes ago" goes on to "3 minutes ago").
private struct LastBackupTime: View {
  let date: Date?

  var body: some View {
    if let date {
      TimelineView(.periodic(from: .now, by: 15)) { _ in
        Text(verbatim: date.formatted(.relative(presentation: .named)))
      }
    } else {
      Text("Not yet")
    }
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
