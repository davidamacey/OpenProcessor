import SwiftUI

extension EnvironmentValues {
  /// How far the rounded corners and the camera reach into a page of `PicturePager`, held sideways: what a person
  /// reads or taps stays clear of them.
  @Entry var pageSides = EdgeInsets()
}

/// Full-screen pictures, one a page, the next one a swipe away. A page is as wide as the screen, so its picture and
/// the bar under it reach both edges when the phone is held sideways.
struct PicturePager<Item, Page: View>: View {
  let items: [Item]
  let id: KeyPath<Item, String>
  @Binding var current: String?
  @ViewBuilder let page: (Item) -> Page

  var body: some View {
    GeometryReader { room in
      ScrollView(.horizontal) {
        LazyHStack(spacing: 0) {
          ForEach(items, id: id) { item in
            page(item)
              .containerRelativeFrame(.horizontal)
              .id(item[keyPath: id])
          }
        }
        .scrollTargetLayout()
      }
      .scrollTargetBehavior(.paging)
      .scrollPosition(id: $current)
      .scrollIndicators(.hidden)
      .ignoresSafeArea(.container, edges: .horizontal)
      .environment(\.pageSides, sides(of: room.safeAreaInsets))
    }
  }

  private func sides(of insets: EdgeInsets) -> EdgeInsets {
    EdgeInsets(top: 0, leading: insets.leading, bottom: 0, trailing: insets.trailing)
  }
}

/// The bar at the bottom of a page: its content clear of the screen's corners, its background from edge to edge.
struct PageBar: ViewModifier {
  @Environment(\.pageSides) private var sides
  let alignment: Alignment

  func body(content: Content) -> some View {
    content
      .padding()
      .padding(sides)
      .frame(maxWidth: .infinity, alignment: alignment)
  }
}
