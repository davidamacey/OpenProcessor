import OPPhoneCore
import SwiftUI

/// What the server knows of one photo: its file, when and where it was taken, its camera, its albums and
/// people and the words found in it. Every word and number is the server's; the sheet only lays them out.
struct InfoSheet: View {
  enum Load {
    case loading
    case failed(String)
    case loaded(PhotoInfo)
  }

  @Environment(\.dismiss) private var dismiss
  @State private var load = Load.loading
  let model: ViewerModel

  var body: some View {
    NavigationStack {
      content
        .navigationTitle("Info")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
          ToolbarItem(placement: .confirmationAction) {
            Button("Done") { dismiss() }
              .accessibilityIdentifier("info.close")
          }
        }
    }
    .task(id: model.current) { await read() }
  }

  @ViewBuilder private var content: some View {
    switch load {
    case .loading:
      ProgressView {
        Text("Reading the photo's details")
      }
      .loadingCaption()
      .frame(maxWidth: .infinity, maxHeight: .infinity)
    case .failed(let sentence):
      ContentUnavailableView {
        Label("Could not read the details", systemImage: "exclamationmark.triangle")
      } description: {
        Text(verbatim: sentence)
      } actions: {
        Button("Try again") { Task { await read() } }
          .accessibilityIdentifier("info.retry")
      }
    case .loaded(let info):
      InfoList(info: info)
    }
  }

  private func read() async {
    guard let imageId = model.current else { return }
    load = .loading
    do {
      load = .loaded(try await model.info(for: imageId))
    } catch {
      load = .failed(BrowseWords.sentence(for: error))
    }
  }
}

private struct InfoList: View {
  let info: PhotoInfo

  var body: some View {
    List {
      wordsSection
      Section("File") {
        row("Name", info.fileName)
        row("Size", ByteCountFormatter.string(fromByteCount: Int64(info.fileSizeBytes), countStyle: .file))
        row("Format", info.fileFormat)
        row("Dimensions", "\(info.width) × \(info.height)")
        row("Color", info.hdrLabel)
        row("Panorama", info.panorama)
        row("Motion", info.motionNote)
      }
      takenSection
      if !info.albums.isEmpty {
        Section("Albums") { ForEach(info.albums, id: \.albumId) { Text(verbatim: $0.title) } }
      }
      peopleSection
      if let text = info.textOcr, !text.isEmpty {
        Section("Text in the photo") { Text(verbatim: text) }
      }
      hintsSection
    }
    .accessibilityIdentifier("info.list")
  }

  @ViewBuilder private var wordsSection: some View {
    if info.title != nil || info.caption != nil || !info.keywords.isEmpty {
      Section("Description") {
        row("Title", info.title)
        row("Caption", info.caption)
        row("Keywords", info.keywords.isEmpty ? nil : info.keywords.joined(separator: ", "))
      }
    }
  }

  @ViewBuilder private var takenSection: some View {
    Section("Taken") {
      row("When", LocalTime.text(info.takenLocal))
      row("Where", info.placeLabel)
      row("Camera", [info.cameraMake, info.cameraModel].compactMap { $0 }.joined(separator: " "))
      row("Lens", info.lensModel)
      row("Focal length", info.focalLengthMm.map { "\(Int($0.rounded())) mm" })
    }
  }

  @ViewBuilder private var peopleSection: some View {
    let names = info.people.compactMap(\.name)
    if !names.isEmpty {
      Section("People") { ForEach(names, id: \.self) { Text(verbatim: $0) } }
    }
    if !info.objects.isEmpty {
      Section("Found in the photo") {
        ForEach(info.objects, id: \.className) { Text(verbatim: $0.displayName) }
      }
    }
  }

  /// What phones read in the photo, after the server's own values and never merged into them.
  @ViewBuilder private var hintsSection: some View {
    if !info.phoneHints.isEmpty {
      Section("Read on your phones") {
        ForEach(Array(info.phoneHints.enumerated()), id: \.offset) { _, hint in
          Text(verbatim: [hint.label, hint.device, hint.model].compactMap { $0 }.joined(separator: " · "))
            .accessibilityIdentifier("info.hint")
        }
      }
    }
  }

  /// A label and its value; no row at all when there is no value.
  @ViewBuilder private func row(_ label: LocalizedStringKey, _ value: String?) -> some View {
    if let value, !value.isEmpty {
      LabeledContent(label) { Text(verbatim: value) }
    }
  }
}

enum LocalTime {
  /// The server's wall-clock time (`2019-06-14T18:22:05`) as the person's date and time text, unshifted.
  static func text(_ takenLocal: String?, locale: Locale = .current) -> String? {
    guard let takenLocal else { return nil }
    let parser = DateFormatter()
    parser.locale = Locale(identifier: "en_US_POSIX")
    parser.timeZone = TimeZone(identifier: "UTC")
    parser.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
    guard let date = parser.date(from: takenLocal) else { return takenLocal }
    let writer = DateFormatter()
    writer.locale = locale
    writer.timeZone = parser.timeZone
    writer.dateStyle = .long
    writer.timeStyle = .short
    return writer.string(from: date)
  }
}
