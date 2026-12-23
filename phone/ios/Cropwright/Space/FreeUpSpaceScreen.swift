import SwiftUI

/// Free up space: the photos the server holds byte for byte, older than the setting and outside the albums
/// kept on this iPhone, offered with their count and size and deleted only after the person confirms here
/// and in the system's own question. Its states: off, checking, nothing to free, ready, deleting, done, failed.
struct FreeUpSpaceScreen: View {
  let controller: SpaceController
  @Environment(\.scenePhase) private var scenePhase

  var body: some View {
    content
      .navigationTitle("Free up space")
      .navigationBarTitleDisplayMode(.inline)
      .task { await controller.check() }
      .onChange(of: scenePhase) { _, phase in
        if phase == .active { Task { await controller.becameActive() } }
      }
      .onDisappear { controller.stop() }
  }

  @ViewBuilder private var content: some View {
    switch controller.state {
    case .off:
      ContentUnavailableView {
        Label("Freeing up space is off", systemImage: "externaldrive.badge.xmark")
      } description: {
        Text("\"Free up space after\" is set to Never. Choose a number of days in Settings to use it.")
          .accessibilityIdentifier("space.off")
      }
    case .idle, .checking:
      VStack(spacing: 12) {
        ProgressView()
        if case .checking(let checked) = controller.state, checked > 0 {
          Text("Checked \(checked) photos with your server")
            .font(.footnote)
            .foregroundStyle(.secondary)
        } else {
          Text("Asking your server which photos it holds")
            .font(.footnote)
            .foregroundStyle(.secondary)
        }
      }
      .loadingCaption()
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("space.loading")
    case .nothing(let notProven):
      ContentUnavailableView {
        Label("Nothing to free up yet", systemImage: "checkmark.circle")
      } description: {
        VStack(spacing: 8) {
          Text("Photos older than \(controller.days) days that your server holds are offered here.")
          NotProvenText(count: notProven)
        }
        .accessibilityIdentifier("space.empty")
      } actions: {
        Button("Check again") { Task { await controller.check() } }
          .accessibilityIdentifier("space.again")
      }
    case .ready(let offer):
      OfferList(controller: controller, offer: offer)
    case .deleting:
      VStack(spacing: 12) {
        ProgressView()
        Text("Deleting from this iPhone")
      }
      .loadingCaption()
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("space.deleting")
    case .done(let deleted, let bytes, let declined, let notProven):
      ContentUnavailableView {
        Label(
          declined ? LocalizedStringKey("Stopped") : "Space freed",
          systemImage: declined ? "hand.raised" : "checkmark.circle")
      } description: {
        VStack(spacing: 8) {
          Text("Photos deleted: \(deleted), \(SpaceWords.size(bytes)).")
          Text("They stay on your server. iOS keeps them in Recently Deleted for 30 days.")
          if declined { Text("You said no to the iOS question, so the rest stays on this iPhone.") }
          NotProvenText(count: notProven)
        }
        .accessibilityIdentifier("space.done")
      } actions: {
        Button("Check again") { Task { await controller.check() } }
          .accessibilityIdentifier("space.again")
      }
    case .failed(let sentence):
      ContentUnavailableView {
        Label("Could not check", systemImage: "exclamationmark.triangle")
      } description: {
        Text(verbatim: sentence).accessibilityIdentifier("space.error")
      } actions: {
        Button("Try again") { Task { await controller.check() } }
          .accessibilityIdentifier("space.again")
      }
    }
  }
}

/// The photos that stay because the server does not prove them, when there are any.
private struct NotProvenText: View {
  let count: Int

  var body: some View {
    if count > 0 { Text("The server could not prove \(count) photos, so they stay on this iPhone.") }
  }
}

/// Sizes as the person reads them.
enum SpaceWords {
  static func size(_ bytes: UInt64) -> String {
    ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
  }
}

/// The offer: how many photos and how much space, the keep albums and the one destructive button.
private struct OfferList: View {
  let controller: SpaceController
  let offer: SpaceOffer
  @State private var confirming = false

  var body: some View {
    List {
      Section {
        LabeledContent("Photos") { Text(offer.refs.count, format: .number) }
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("space.count")
        LabeledContent("Space", value: SpaceWords.size(offer.bytes))
          .accessibilityElement(children: .combine)
          .accessibilityIdentifier("space.bytes")
      } header: {
        Text("Can be removed from this iPhone")
      } footer: {
        Text(
          """
          Your server holds each of these byte for byte; it was checked just now. \
          Older than \(controller.days) days.
          """)
      }
      Section {
        NavigationLink {
          KeepAlbumPicker(controller: controller)
        } label: {
          LabeledContent("Keep on this iPhone", value: keepWords)
        }
        .accessibilityIdentifier("space.keep")
      } footer: {
        if offer.keptByAlbum > 0 { Text("\(offer.keptByAlbum) photos are kept by your albums.") }
      }
      Section {
        Button(role: .destructive) {
          confirming = true
        } label: {
          Label("Free up \(SpaceWords.size(offer.bytes))", systemImage: "trash")
        }
        .accessibilityIdentifier("space.free")
      }
    }
    .alert(
      "Delete \(offer.refs.count) photos from this iPhone", isPresented: $confirming
    ) {
      Button("Delete \(offer.refs.count) photos", role: .destructive) {
        Task { await controller.deleteOffered() }
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        """
        \(SpaceWords.size(offer.bytes)) is freed. The photos stay on your server. \
        iOS asks you once more and keeps them in Recently Deleted for 30 days.
        """)
    }
  }

  private var keepWords: String {
    let count = controller.keep.albums.count
    return count == 0 ? String(localized: "No albums") : String(localized: "Albums chosen: \(count)")
  }
}

/// The albums whose photos are never offered for deletion.
struct KeepAlbumPicker: View {
  let controller: SpaceController
  @State private var chosen: Set<String> = []

  var body: some View {
    List {
      Section {
        ForEach(controller.albums) { album in
          Button {
            if chosen.contains(album.id) { chosen.remove(album.id) } else { chosen.insert(album.id) }
            controller.chooseKept(chosen)
          } label: {
            HStack {
              Text(verbatim: album.title)
              Spacer()
              if chosen.contains(album.id) {
                Image(systemName: "checkmark").accessibilityHidden(true)
              }
            }
          }
          .foregroundStyle(.primary)
          .accessibilityAddTraits(chosen.contains(album.id) ? .isSelected : [])
          .accessibilityIdentifier("keep.row.\(album.id)")
        }
      } footer: {
        Text("Photos in these albums stay on this iPhone, however old they are.")
      }
    }
    .navigationTitle("Keep on this iPhone")
    .navigationBarTitleDisplayMode(.inline)
    .task {
      await controller.loadAlbums()
      chosen = controller.keep.albums
    }
  }
}
