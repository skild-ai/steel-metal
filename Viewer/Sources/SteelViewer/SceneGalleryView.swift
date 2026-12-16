// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SteelViewerRender
import SwiftUI

/// The gallery window's content: the open scene in the viewer, or the gallery over it.
public struct SceneGalleryView: View {
    @ObservedObject var gallery: SceneGallery

    public init(gallery: SceneGallery) { self.gallery = gallery }

    public var body: some View {
        if let scene = gallery.scene, !gallery.showsGallery {
            ViewerView(model: scene.model, onMenu: gallery.showGallery)
        } else {
            GalleryGrid(gallery: gallery, thumbnails: gallery.thumbnails)
                .frame(minWidth: 640, minHeight: 420)
        }
    }
}

/// The WebGPU gallery's look (apps/viewer/src/demo/galleryStyles.ts in steel-webgpu).
private enum GalleryStyle {
    static let background = rgb(0x16191c)
    static let text = rgb(0xe6ebef)
    static let muted = rgb(0x9aa7b2)
    static let rule = rgb(0x34404a)
    static let card = rgb(0x22282e)
    static let thumbnail = rgb(0x1d2125)
    static let current = rgb(0x9fd3ff)
    static let button = rgb(0x2c3640)
    static let buttonBorder = rgb(0x45525e)
    static let error = rgb(0xffb4a8)

    static let font = Font.system(size: 13, design: .monospaced)
    static let maxWidth: CGFloat = 1400
    static let cardMinimumWidth: CGFloat = 360
    static let gap: CGFloat = 14
    /// The descriptions' 1.4 line height, over the monospaced font's own.
    static let lineSpacing: CGFloat = 3

    private static func rgb(_ hex: UInt32) -> Color {
        Color(red: Double(hex >> 16 & 0xff) / 255, green: Double(hex >> 8 & 0xff) / 255, blue: Double(hex & 0xff) / 255)
    }
}

private struct GalleryGrid: View {
    @ObservedObject var gallery: SceneGallery
    @ObservedObject var thumbnails: GalleryThumbnails

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                header
                if let failure = gallery.failure {
                    Text(failure)
                        .foregroundStyle(GalleryStyle.error)
                        .textSelection(.enabled)
                        .padding(.bottom, 16)
                }
                ForEach(Array(gallery.index.categories.enumerated()), id: \.element.id) { position, category in
                    section(category, first: position == 0)
                }
            }
            .frame(maxWidth: GalleryStyle.maxWidth)
            .padding(EdgeInsets(top: 20, leading: 16, bottom: 32, trailing: 16))
            .frame(maxWidth: .infinity)
        }
        .background(GalleryStyle.background)
        .foregroundStyle(GalleryStyle.text)
        .font(GalleryStyle.font)
        .environment(\.colorScheme, .dark)
        .overlay {
            if gallery.loading != nil {
                Text("Loading scene...")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(GalleryStyle.background.opacity(0.85))
                    .foregroundStyle(GalleryStyle.text)
                    .font(GalleryStyle.font)
            }
        }
    }

    private var header: some View {
        HStack {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("Scenes").fontWeight(.semibold)
                Text("\(gallery.index.entries.count)").foregroundStyle(GalleryStyle.muted)
            }
            .font(.system(size: 22, design: .monospaced))
            Spacer()
            if gallery.scene != nil {
                Button("Close", action: gallery.closeGallery)
                    .buttonStyle(GalleryButtonStyle())
                    .keyboardShortcut(.cancelAction)
                    .help("Back to the scene (Escape)")
            }
        }
        .padding(.bottom, 16)
    }

    private func section(_ category: SceneIndex.Category, first: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(category.name)
                .font(.system(size: 20, weight: .semibold, design: .monospaced))
                .padding(.bottom, 8)
            Rectangle().fill(GalleryStyle.rule).frame(height: 1)
                .padding(.bottom, 14)
            LazyVGrid(
                columns: [GridItem(.adaptive(minimum: GalleryStyle.cardMinimumWidth), spacing: GalleryStyle.gap)],
                spacing: GalleryStyle.gap
            ) {
                ForEach(category.entries) { entry in
                    Button {
                        gallery.pick(entry)
                    } label: {
                        GalleryCard(
                            entry: entry, thumbnail: thumbnails.images[entry.name],
                            isCurrent: entry.name == gallery.scene?.entry.name)
                    }
                    .buttonStyle(GalleryCardStyle())
                    .onAppear { thumbnails.cardAppeared(entry.name) }
                    .onDisappear { thumbnails.cardDisappeared(entry.name) }
                }
            }
        }
        .padding(.top, first ? 0 : 34)
    }
}

/// A scene's card: its initial state, title, and short description (the full one on hover).
private struct GalleryCard: View {
    let entry: SceneIndex.Entry
    let thumbnail: GalleryThumbnails.Thumbnail?
    let isCurrent: Bool
    @ViewState private var pointing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            GalleryStyle.thumbnail
                .aspectRatio(16 / 10, contentMode: .fit)
                .overlay { image }
                .clipped()
            Text(entry.title)
                .fontWeight(.semibold)
                .padding(EdgeInsets(top: 8, leading: 10, bottom: 2, trailing: 10))
            Text(entry.short ?? entry.about)
                .foregroundStyle(GalleryStyle.muted)
                .lineSpacing(GalleryStyle.lineSpacing)
                .lineLimit(3)
                .help(entry.about)
                .padding(EdgeInsets(top: 0, leading: 10, bottom: 10, trailing: 10))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(GalleryStyle.card)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(isCurrent ? GalleryStyle.current : GalleryStyle.rule))
        // The current card's second ring, just outside the border.
        .background(RoundedRectangle(cornerRadius: 9).fill(isCurrent ? GalleryStyle.current : .clear).padding(-1))
        .contentShape(RoundedRectangle(cornerRadius: 8))
        .onHover { inside in
            pointing = inside
            if inside { NSCursor.pointingHand.push() } else { NSCursor.pop() }
        }
        .onDisappear { if pointing { NSCursor.pop() } }
    }

    @ViewBuilder private var image: some View {
        switch thumbnail {
        case .ready(let image):
            Image(nsImage: image).resizable().scaledToFill()
        case .failed(let message):
            Text(message)
                .foregroundStyle(GalleryStyle.error)
                .lineLimit(8)
                .help(message)
                .padding(10)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        case nil:
            EmptyView()
        }
    }
}

/// Cards draw no pressed state, as in the WebGPU gallery.
private struct GalleryCardStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { configuration.label }
}

/// The WebGPU gallery's Close button.
private struct GalleryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .padding(EdgeInsets(top: 4, leading: 10, bottom: 4, trailing: 10))
            .background(GalleryStyle.button, in: RoundedRectangle(cornerRadius: 5))
            .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(GalleryStyle.buttonBorder))
            .font(GalleryStyle.font)
            .foregroundStyle(GalleryStyle.text)
    }
}
