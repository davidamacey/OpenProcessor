import SwiftUI

/// The first screen is the phase of the connect flow; once a library is chosen, the four tabs.
struct RootView: View {
  @Environment(AppModel.self) private var model

  var body: some View {
    Group {
      switch model.phase {
      case .connect:
        NavigationStack { ConnectView() }
      case .chooseLibrary:
        NavigationStack { LibraryChoiceView() }
      case .registering:
        NavigationStack { RegisteringView() }
      case .ready:
        MainTabs()
      }
    }
    .task { await model.start() }
  }
}
