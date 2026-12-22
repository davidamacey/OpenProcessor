import SwiftUI

/// Which of the person's libraries this iPhone backs up into.
struct LibraryChoiceView: View {
  @Environment(AppModel.self) private var model

  var body: some View {
    List {
      switch model.libraries {
      case .loading:
        HStack {
          ProgressView()
          Text("Finding your libraries")
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("library.loading")
      case .failed(let sentence):
        Section {
          Text(verbatim: sentence)
            .foregroundStyle(.red)
            .accessibilityIdentifier("library.error")
          Button("Try again", systemImage: "arrow.clockwise") { Task { await model.loadLibraries() } }
            .accessibilityIdentifier("library.retry")
        }
      case .loaded(let found) where found.isEmpty:
        Section {
          Label("You do not own a library on this server yet.", systemImage: "tray")
            .accessibilityIdentifier("library.empty")
          Button("Check again", systemImage: "arrow.clockwise") { Task { await model.loadLibraries() } }
            .accessibilityIdentifier("library.retry")
        } footer: {
          Text("Create a library on the server's web page, then check again.")
        }
      case .loaded(let found):
        Section {
          ForEach(found) { library in
            Button {
              Task { await model.choose(library) }
            } label: {
              VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: library.displayName).font(.headline)
                Text(verbatim: library.slug).font(.footnote).foregroundStyle(.secondary)
              }
            }
            .accessibilityIdentifier("library.row.\(library.slug)")
          }
        } header: {
          Text("Back up into")
        }
      }
    }
    .navigationTitle("Library")
    .toolbar {
      ToolbarItem(placement: .topBarTrailing) {
        Button("Sign out", role: .destructive) { Task { await model.signOut() } }
          .accessibilityIdentifier("library.signout")
      }
    }
    .signOutFailedAlert(model)
    .leavingProgress(model.leaving)
  }
}

/// Telling the server about this iPhone, after the library is chosen.
struct RegisteringView: View {
  @Environment(AppModel.self) private var model

  var body: some View {
    List {
      switch model.registration {
      case .working:
        HStack {
          ProgressView()
          Text("Adding this iPhone to the library")
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("register.working")
      case .failed(let sentence):
        Section {
          Text(verbatim: sentence)
            .foregroundStyle(.red)
            .accessibilityIdentifier("register.error")
          Button("Try again", systemImage: "arrow.clockwise") { Task { await model.register() } }
            .accessibilityIdentifier("register.retry")
          Button("Choose another library", systemImage: "list.bullet") {
            Task { await model.chooseAnotherLibrary() }
          }
          .accessibilityIdentifier("register.other")
        }
      }
    }
    .navigationTitle("This iPhone")
  }
}
