import OPPhoneCore
import Observation
import SwiftUI

/// The state of the open viewer: the photos it swipes between, which one is showing, and the acts on it.
/// A photo the store no longer holds is dropped at once, so a withdrawn photo never stays on screen.
@MainActor
@Observable
final class ViewerModel {
  let hub: LibraryHub
  let hdr: HdrContext
  private(set) var ids: [String]
  var current: String?
  private(set) var photo: Photo?
  private(set) var issue: String?
  private var details: [String: PhotoInfo] = [:]

  init(hub: LibraryHub, ids: [String], start: String, hdr: HdrContext = .live()) {
    self.hub = hub
    self.hdr = hdr
    self.ids = ids
    current = start
    photo = read(start)
  }

  /// The store's row of a photo (in stub mode with a sample, read as the sample's HDR kind).
  func read(_ imageId: String) -> Photo? {
    guard let held = try? hub.reader.photo(imageId: imageId) else { return nil }
    return hdr.stub?.photo(held) ?? held
  }

  var isEmpty: Bool { ids.isEmpty }

  var position: Int? { current.flatMap { ids.firstIndex(of: $0) } }

  /// After a change of the store or a swipe: drop the photos on and beside the screen that the store no
  /// longer holds, and read the showing one again.
  func revalidate() {
    guard let index = position else { return }
    let around = ids[max(0, index - 2)...min(ids.count - 1, index + 2)]
    for imageId in around where !hub.holdsPhoto(imageId) { remove(imageId) }
    if let current, let fresh = read(current) { photo = fresh }
  }

  func remove(_ imageId: String) {
    guard let index = ids.firstIndex(of: imageId) else { return }
    ids.remove(at: index)
    details[imageId] = nil
    guard current == imageId else { return }
    current = ids.isEmpty ? nil : ids[min(index, ids.count - 1)]
    photo = current.flatMap { read($0) }
  }

  /// The message of a failed act goes with the next one.
  func dismissIssue() { issue = nil }

  /// The heart: the server first, then the phone's copy (the core does both).
  func toggleFavourite() async {
    guard let held = photo else { return }
    dismissIssue()
    do {
      photo = try await hub.browse.setFavourite(
        imageId: held.imageId, favourite: !held.favourite, cancel: CancelToken())
    } catch PhoneError.Gone {
      remove(held.imageId)
    } catch {
      issue = BrowseWords.sentence(for: error)
    }
  }

  /// What the info sheet shows, asked of the server once per photo; asked again while the analysis that finds the
  /// boxes to cover has not settled.
  func info(for imageId: String) async throws -> PhotoInfo {
    if let held = details[imageId], !held.redactPending { return held }
    let fresh = try await hub.browse.detail(imageId: imageId, cancel: CancelToken())
    details[imageId] = fresh
    return fresh
  }
}

/// Opens one photo full screen, with the ones around it a swipe away.
struct ViewerScreen: View {
  @Environment(\.dismiss) private var dismiss
  @State private var model: ViewerModel
  @State private var showingInfo = false

  init(hub: LibraryHub, ids: [String], start: String) {
    _model = State(initialValue: ViewerModel(hub: hub, ids: ids, start: start))
  }

  var body: some View {
    NavigationStack {
      pager
        .background(Color.black)
        .overlay(alignment: .top) { issueNote }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { toolbar }
        .sheet(isPresented: $showingInfo) { InfoSheet(model: model) }
    }
    .preferredColorScheme(.dark)
    .onChange(of: model.hub.version) { model.revalidate() }
    .onChange(of: model.current) {
      model.dismissIssue()
      model.revalidate()
    }
    .onChange(of: model.isEmpty) {
      if model.isEmpty { dismiss() }
    }
  }

  private var title: Text {
    guard let index = model.position else { return Text("Photo") }
    return Text("\(index + 1) of \(model.ids.count)")
  }

  @ViewBuilder private var issueNote: some View {
    if let issue = model.issue {
      Text(verbatim: issue)
        .font(.footnote)
        .padding(8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))
        .padding()
        .accessibilityIdentifier("viewer.issue")
    }
  }

  private var pager: some View {
    ScrollView(.horizontal) {
      LazyHStack(spacing: 0) {
        ForEach(model.ids, id: \.self) { imageId in
          ViewerPage(viewer: model, imageId: imageId)
            .containerRelativeFrame(.horizontal)
            .id(imageId)
        }
      }
      .scrollTargetLayout()
    }
    .scrollTargetBehavior(.paging)
    .scrollPosition(id: $model.current)
    .scrollIndicators(.hidden)
  }

  @ToolbarContentBuilder private var toolbar: some ToolbarContent {
    ToolbarItem(placement: .cancellationAction) {
      Button("Done") { dismiss() }
        .accessibilityIdentifier("viewer.close")
    }
    ToolbarItemGroup(placement: .primaryAction) {
      let favourite = model.photo?.favourite ?? false
      Button {
        Task { await model.toggleFavourite() }
      } label: {
        Label(
          favourite ? LocalizedStringKey("Remove from favourites") : LocalizedStringKey("Add to favourites"),
          systemImage: favourite ? "heart.fill" : "heart")
      }
      .disabled(model.photo == nil)
      .accessibilityIdentifier("viewer.favourite")
      Button {
        model.dismissIssue()
        showingInfo = true
      } label: {
        Label("Info", systemImage: "info.circle")
      }
      .disabled(model.photo == nil)
      .accessibilityIdentifier("viewer.info")
    }
  }
}
