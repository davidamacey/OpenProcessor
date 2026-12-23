import Foundation
import SwiftUI

/// The albums the person chose to back up: a file beside the core's store, one album identifier a line;
/// no file backs up every photo.
struct ScopeStore: Sendable {
  let file: URL

  init(folder: URL) {
    file = folder.appendingPathComponent("backup_albums", isDirectory: false)
  }

  func load() -> BackupScope {
    guard let text = try? String(contentsOf: file, encoding: .utf8) else { return .everything }
    let albums = Set(text.split(separator: "\n").map(String.init))
    return albums.isEmpty ? .everything : .albums(albums)
  }

  func save(_ scope: BackupScope) {
    switch scope {
    case .everything:
      try? FileManager.default.removeItem(at: file)
    case .albums(let albums):
      try? albums.sorted().joined(separator: "\n").write(to: file, atomically: true, encoding: .utf8)
    }
  }
}

/// Chooses what this iPhone backs up: every photo, or the photos of some albums. Ticking only changes a draft; "Review
/// and start" asks, with the count and size, and nothing is sent until the person taps Start backup. Cancel keeps the
/// choice that was in force.
struct AlbumPicker: View {
  let controller: BackupController
  @State private var albums: [LibraryAlbum]?
  @State private var draft: BackupScope
  @State private var estimating = false
  @State private var review: ScopeEstimate?

  init(controller: BackupController) {
    self.controller = controller
    _draft = State(initialValue: controller.scope)
  }

  var body: some View {
    List {
      Section {
        Button {
          draft = .everything
        } label: {
          row(title: Text("All photos"), chosen: draft == .everything)
        }
        .accessibilityIdentifier("album.all")
      } footer: {
        Text("New photos are backed up as they arrive.")
      }
      Section("Albums") {
        switch albums {
        case nil:
          ProgressView().accessibilityIdentifier("album.loading")
        case let found? where found.isEmpty:
          Text("This iPhone has no albums of its own.").accessibilityIdentifier("album.empty")
        case let found?:
          ForEach(found) { album in
            Button {
              toggle(album)
            } label: {
              row(title: Text(album.title), detail: Text(album.count, format: .number), chosen: isChosen(album))
            }
            .accessibilityIdentifier("album.row.\(album.id)")
          }
        }
      }
      Section {
        Button {
          Task { await askFirst() }
        } label: {
          HStack {
            Text("Review and start")
            if estimating { ProgressView() }
          }
        }
        .disabled(draft == controller.scope || estimating)
        .accessibilityIdentifier("album.review")
      } footer: {
        Text("Nothing is sent until you start the backup.")
      }
    }
    .navigationTitle("What to back up")
    .navigationBarTitleDisplayMode(.inline)
    .task { albums = await controller.albums() }
    .sheet(item: $review) { estimate in
      ConfirmScope(
        estimate: estimate, wifiOnly: controller.parts.settings.wifiOnly,
        start: {
          controller.choose(draft)
          review = nil
        },
        cancel: {
          draft = controller.scope
          review = nil
        })
    }
  }

  private func row(title: Text, detail: Text? = nil, chosen: Bool) -> some View {
    HStack {
      title.foregroundStyle(.primary)
      Spacer()
      if let detail { detail.foregroundStyle(.secondary) }
      Image(systemName: chosen ? "checkmark.circle.fill" : "circle")
        .foregroundStyle(chosen ? Color.accentColor : .secondary)
        .accessibilityHidden(true)
    }
    .accessibilityElement(children: .combine)
    .accessibilityAddTraits(chosen ? .isSelected : [])
  }

  private func isChosen(_ album: LibraryAlbum) -> Bool {
    guard case .albums(let chosen) = draft else { return false }
    return chosen.contains(album.id)
  }

  private func toggle(_ album: LibraryAlbum) {
    var chosen: Set<String> = []
    if case .albums(let current) = draft { chosen = current }
    if chosen.contains(album.id) { chosen.remove(album.id) } else { chosen.insert(album.id) }
    draft = chosen.isEmpty ? .everything : .albums(chosen)
  }

  private func askFirst() async {
    estimating = true
    review = await controller.estimate(in: draft)
    estimating = false
  }
}

extension ScopeEstimate: Identifiable {
  var id: String { words }
}

/// The question before a backup of a new choice starts: how many and how big, then Start backup or Cancel.
private struct ConfirmScope: View {
  let estimate: ScopeEstimate
  let wifiOnly: Bool
  let start: () -> Void
  let cancel: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      Text("Back up this choice?").font(.title3.bold())
      Text(verbatim: estimate.words)
        .font(.headline)
        .accessibilityIdentifier("album.confirm.summary")
      Group {
        if wifiOnly {
          Text("Photos and videos already on your server are skipped. They are sent over Wi-Fi only.")
        } else {
          Text("Photos and videos already on your server are skipped. They are sent over the networks you allowed.")
        }
      }
      .font(.footnote)
      .foregroundStyle(.secondary)
      Button(action: start) {
        Text("Start backup").frame(maxWidth: .infinity)
      }
      .buttonStyle(.borderedProminent)
      .disabled(estimate.items == 0)
      .accessibilityIdentifier("album.start")
      Button("Cancel", role: .cancel, action: cancel)
        .frame(maxWidth: .infinity)
        .accessibilityIdentifier("album.cancel")
    }
    .padding(24)
    .presentationDetents([.medium])
  }
}
