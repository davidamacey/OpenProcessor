import SwiftUI

/// Stub mode with `-stub-still`: every activity spinner below is one fixed picture. The system's spinner turns by the
/// clock, so two screenshots of a loading state never show the same frame.
struct SpinnerStillness: ViewModifier {
  let still: Bool

  func body(content: Content) -> some View {
    if still {
      content.progressViewStyle(StillSpinnerStyle())
    } else {
      content
    }
  }
}

/// A spinner that stands still, at the text's size like the system's; a progress bar keeps the system's look.
/// https://developer.apple.com/documentation/swiftui/progressviewstyle
private struct StillSpinnerStyle: ProgressViewStyle {
  func makeBody(configuration: Configuration) -> some View {
    if configuration.fractionCompleted == nil {
      VStack {
        Image(systemName: "progress.indicator")
        configuration.label
      }
      .foregroundStyle(.secondary)
    } else {
      ProgressView(configuration)
    }
  }
}
