import SwiftUI

extension EnvironmentValues {
  /// A time told as "3 seconds ago" shows one fixed answer.
  @Entry var clockStandsStill = false
}

/// Stub mode with `-stub-still`: what the clock moves stands still, so two screenshots of a state are the same. The
/// system's spinner turns by the clock, and "3 seconds ago" depends on how fast the test got there.
struct StillScreen: ViewModifier {
  let still: Bool

  func body(content: Content) -> some View {
    if still {
      content.progressViewStyle(StillSpinnerStyle()).environment(\.clockStandsStill, true)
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
