import OPPhoneCore
import SwiftUI

/// One shared photo full screen, with the others of its album a swipe away. It shows the picture and what the
/// share lets out (a date, a place, a file name); it has no favourite, no info sheet and no delete.
struct SharedViewerScreen: View {
  @Environment(\.dismiss) private var dismiss
  let hub: LibraryHub
  let album: SharedAlbum
  @State private var photos: [SharedPhoto]
  @State private var current: String?

  init(hub: LibraryHub, album: SharedAlbum, photos: [SharedPhoto], start: String) {
    self.hub = hub
    self.album = album
    _photos = State(initialValue: photos)
    _current = State(initialValue: start)
  }

  /// A photo the owner withdrew leaves the viewer at the next change of the store; a read that fails drops nothing.
  private func revalidate() {
    guard let held = try? SharedLists.photos(hub.sharedReader, of: album) else { return }
    let ids = Set(held.map(\.imageId))
    photos = photos.filter { ids.contains($0.imageId) }
    if photos.isEmpty { dismiss() }
  }

  private var title: Text {
    guard let index = photos.firstIndex(where: { $0.imageId == current }) else { return Text("Photo") }
    return Text("\(index + 1) of \(photos.count)")
  }

  var body: some View {
    NavigationStack {
      ScrollView(.horizontal) {
        LazyHStack(spacing: 0) {
          ForEach(photos, id: \.imageId) { photo in
            SharedPage(hub: hub, photo: photo)
              .containerRelativeFrame(.horizontal)
              .id(photo.imageId)
          }
        }
        .scrollTargetLayout()
      }
      .scrollTargetBehavior(.paging)
      .scrollPosition(id: $current)
      .scrollIndicators(.hidden)
      .background(Color.black)
      .navigationTitle(title)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .cancellationAction) {
          Button("Done") { dismiss() }
            .accessibilityIdentifier("shared.viewer.close")
        }
      }
    }
    .preferredColorScheme(.dark)
    .onChange(of: hub.version) { revalidate() }
  }
}

private struct SharedPage: View {
  @State private var preview: SharedPictureOutcome?
  let hub: LibraryHub
  let photo: SharedPhoto

  var body: some View {
    VStack {
      picture
        .frame(maxWidth: .infinity, maxHeight: .infinity)
      caption
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.ultraThinMaterial)
    }
    .task(id: photo.imageId) {
      preview = await hub.sharedLoader.image(shareId: photo.shareId, imageId: photo.imageId, kind: .preview)
    }
  }

  @ViewBuilder private var picture: some View {
    switch preview {
    case .image(let image):
      Image(uiImage: image).resizable().scaledToFit()
        .accessibilityLabel(Text(verbatim: photo.alt))
        .accessibilityIdentifier("shared.viewer.picture")
    case .failed(let sentence):
      Text(verbatim: sentence).font(.footnote).accessibilityIdentifier("shared.viewer.failure")
    case nil:
      if let held = hub.sharedLoader.cached(photo.imageId, .thumbnail) ?? PictureMaking.placeholder(photo.thumbhash) {
        Image(uiImage: held).resizable().scaledToFit()
      } else {
        ProgressView()
      }
    }
  }

  @ViewBuilder private var caption: some View {
    VStack(alignment: .leading, spacing: 2) {
      if let place = photo.place { Text(verbatim: place) }
      if let taken = photo.takenLocal { Text(verbatim: SharedCaption.date(taken)).foregroundStyle(.secondary) }
      if let name = photo.fileName { Text(verbatim: name).foregroundStyle(.secondary) }
    }
    .font(.footnote)
    .accessibilityIdentifier("shared.viewer.caption")
  }
}

enum SharedCaption {
  /// The capture time on the wall clock where the photo was taken, as the person's calendar writes a date.
  static func date(_ local: String) -> String {
    let parser = DateFormatter()
    parser.locale = Locale(identifier: "en_US_POSIX")
    parser.timeZone = TimeZone(identifier: "UTC")
    parser.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
    guard let date = parser.date(from: String(local.prefix(19))) else { return local }
    let style = DateFormatter()
    style.timeZone = TimeZone(identifier: "UTC")
    style.dateStyle = .medium
    style.timeStyle = .short
    return style.string(from: date)
  }
}
