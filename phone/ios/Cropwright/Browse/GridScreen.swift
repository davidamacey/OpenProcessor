import SwiftUI

/// The photo the person opened from a grid.
struct OpenedPhoto: Identifiable {
  let id: String
}

/// A grid of photos with its four states: reading, failed (with the sentence the core or the server gave),
/// empty (with one next step) and full. The timeline, the favourites and an album are this screen over
/// different sources.
struct GridScreen: View {
  @Environment(LibraryHub.self) private var hub
  @State private var model: GridModel
  @State private var opened: OpenedPhoto?
  @State private var pictureNote: String?
  let title: Text
  let emptyTitle: LocalizedStringKey
  let emptyMessage: LocalizedStringKey
  let showsHeaders: Bool

  init(
    source: GridSource, title: Text, emptyTitle: LocalizedStringKey, emptyMessage: LocalizedStringKey,
    showsHeaders: Bool = false
  ) {
    _model = State(initialValue: GridModel(source: source))
    self.title = title
    self.emptyTitle = emptyTitle
    self.emptyMessage = emptyMessage
    self.showsHeaders = showsHeaders
  }

  private var state: ContentState {
    if case .failed(let sentence) = model.phase { return .failed(sentence) }
    return hub.state(isEmpty: model.isEmpty)
  }

  var body: some View {
    content
      .navigationTitle(title)
      .navigationBarTitleDisplayMode(.inline)
      .task {
        model.reload()
        await hub.refreshIfNeeded()
      }
      .onChange(of: hub.version) { model.reload() }
      .onChange(of: hub.syncState) {
        if hub.syncState == .idle { pictureNote = nil }
      }
      .fullScreenCover(item: $opened) { photo in
        ViewerScreen(hub: hub, ids: model.orderedIds, start: photo.id)
      }
  }

  @ViewBuilder private var content: some View {
    switch state {
    case .loading:
      ProgressView {
        Text("Reading your library")
      }
      .loadingCaption()
      .frame(maxWidth: .infinity, maxHeight: .infinity)
    case .failed(let sentence):
      ContentUnavailableView {
        Label("Could not read your library", systemImage: "exclamationmark.triangle")
      } description: {
        Text(verbatim: sentence)
      } actions: {
        retryButton("Try again")
      }
    case .empty:
      ContentUnavailableView {
        Label(emptyTitle, systemImage: "photo.on.rectangle")
      } description: {
        Text(emptyMessage)
      } actions: {
        retryButton("Check the server")
      }
    case .full:
      grid.safeAreaInset(edge: .top, spacing: 0) { banner }
    }
  }

  private func retryButton(_ label: LocalizedStringKey) -> some View {
    Button(label) {
      Task {
        await hub.refresh()
        model.reload()
      }
    }
    .accessibilityIdentifier("browse.retry")
  }

  private var grid: some View {
    PhotoGrid(
      sections: model.sections, photos: model.photos, changed: model.changed, showsHeaders: showsHeaders,
      loader: hub.loader, covers: hub.covers, coverRevision: hub.covers.revision,
      onOpen: { opened = OpenedPhoto(id: $0) }, onNearEnd: { model.loadMore() },
      onRefresh: { await hub.refresh() }, onPictureFailed: { pictureNote = $0 })
  }

  @ViewBuilder private var banner: some View {
    if let note = hub.syncNote ?? pictureNote {
      Label {
        Text(verbatim: note)
      } icon: {
        Image(systemName: "exclamationmark.circle")
      }
      .font(.footnote)
      .padding(8)
      .frame(maxWidth: .infinity, alignment: .leading)
      .background(.bar)
      .accessibilityIdentifier("browse.banner")
    }
  }
}
