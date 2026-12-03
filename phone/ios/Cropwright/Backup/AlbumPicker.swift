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

/// Chooses what this iPhone backs up: every photo, or the photos of some albums.
struct AlbumPicker: View {
  let controller: BackupController
  @State private var albums: [LibraryAlbum]?

  var body: some View {
    List {
      Section {
        Button {
          controller.choose(.everything)
        } label: {
          row(title: Text("All photos"), chosen: controller.scope == .everything)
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
    }
    .navigationTitle("What to back up")
    .task { albums = await controller.albums() }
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
    guard case .albums(let chosen) = controller.scope else { return false }
    return chosen.contains(album.id)
  }

  private func toggle(_ album: LibraryAlbum) {
    var chosen: Set<String> = []
    if case .albums(let current) = controller.scope { chosen = current }
    if chosen.contains(album.id) { chosen.remove(album.id) } else { chosen.insert(album.id) }
    controller.choose(chosen.isEmpty ? .everything : .albums(chosen))
  }
}
