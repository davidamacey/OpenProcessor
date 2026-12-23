import SwiftUI

extension View {
  /// The words under a screen's spinner: at large text sizes they take several lines, which stay centered under it and
  /// clear of the screen's sides.
  func loadingCaption() -> some View {
    multilineTextAlignment(.center).padding(.horizontal)
  }
}
