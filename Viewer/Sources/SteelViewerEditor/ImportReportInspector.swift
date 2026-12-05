// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import SteelViewer
import SwiftUI

struct ImportReportInspector: View {
    let name: String
    let report: AssetImportReport
    @ViewState private var showingReport = false

    init(name: String, report: AssetImportReport) {
        self.name = name
        self.report = report
    }

    var body: some View {
        Button("Import report…") { showingReport = true }
            .popover(isPresented: $showingReport) {
                VStack(alignment: .leading, spacing: 12) {
                    Text(name).font(.headline)
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            section("Ignored", entries: report.ignored)
                            section("Conversions", entries: report.conversions)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.textSelection(.enabled)
                }
                .padding().frame(width: 440, height: 300)
            }
    }

    private func section(_ title: String, entries: [AssetImportReport.Entry]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("\(title) (\(entries.count))").font(.subheadline.bold())
            ForEach(entries.indices, id: \.self) { index in
                Text(entries[index].description)
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
