import Observation
import UIKit
import VisionKit

/// What VisionKit found in one picture.
typealias LiveTextResult = ImageAnalysis

/// Reads the text in a picture.
@MainActor
protocol TextAnalyzing {
  func analyze(_ image: UIImage) async -> LiveTextResult?
}

/// VisionKit's own analyzer (https://developer.apple.com/documentation/visionkit/imageanalyzer). A picture it
/// cannot read has no selectable text; Live Text is an addition to the viewer, so a failed read shows the
/// picture as it always did.
struct SystemTextAnalyzer: TextAnalyzing {
  static var isSupported: Bool { ImageAnalyzer.isSupported }

  func analyze(_ image: UIImage) async -> LiveTextResult? {
    let configuration = ImageAnalyzer.Configuration([.text, .machineReadableCode])
    return try? await ImageAnalyzer().analyze(image, configuration: configuration)
  }
}

/// Live Text of the picture on one viewer page. The analysis starts only when the person has stayed on the photo
/// for `dwell`: a page the person swipes past is cancelled while it waits and nothing is read.
@MainActor
@Observable
final class LiveTextModel {
  static let dwell: Duration = .milliseconds(700)

  private(set) var analysis: LiveTextResult?
  @ObservationIgnored private var analysed: UIImage?
  @ObservationIgnored private let analyzer: any TextAnalyzing
  @ObservationIgnored private let supported: Bool
  @ObservationIgnored private let pause: @Sendable (Duration) async throws -> Void

  init(
    analyzer: any TextAnalyzing = SystemTextAnalyzer(), supported: Bool = SystemTextAnalyzer.isSupported,
    pause: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
  ) {
    self.analyzer = analyzer
    self.supported = supported
    self.pause = pause
  }

  /// Wait for the person to stay, then read `image`; a picture already read is not read again.
  func settle(on image: UIImage) async {
    guard supported, analysed !== image else { return }
    analysis = nil
    do { try await pause(Self.dwell) } catch { return }
    guard !Task.isCancelled else { return }
    let result = await analyzer.analyze(image)
    guard !Task.isCancelled else { return }
    analysed = image
    analysis = result
  }
}

/// The VisionKit interaction on the picture's image view: text can be selected and copied, and phone numbers,
/// addresses and links can be tapped.
@MainActor
final class LiveTextInteraction {
  private let interaction = ImageAnalysisInteraction()

  func attach(to view: UIImageView) {
    interaction.preferredInteractionTypes = []
    view.addInteraction(interaction)
  }

  func show(_ analysis: LiveTextResult?) {
    guard interaction.analysis !== analysis else { return }
    interaction.analysis = analysis
    interaction.preferredInteractionTypes = analysis == nil ? [] : [.textSelection, .dataDetectors]
  }
}
