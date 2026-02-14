#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Input:  paper_classified_results.xlsx
Cols:   doi, Paperid, title, cleaned_abstract, year, journal, class

Outputs:
1) paper_classified_summary.xlsx
   - class_counts: 每一类总计多少个（count）
   - overview / year_class_long / year_class_pivot
2) class_counts_by_year.html (可交互)
   - 点击图例(legend)选择某一类：其它类自动变灰；再次点击恢复
"""

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio


def build_interactive_html(pivot: pd.DataFrame, html_path: Path) -> None:
    # pivot: index=year, columns=class, values=count
    fig = go.Figure()

    years = pivot.index.astype(int).tolist()
    for cls in pivot.columns:
        fig.add_trace(
            go.Scatter(
                x=years,
                y=pivot[cls].astype(int).tolist(),
                mode="lines+markers",
                name=str(cls),
                opacity=1.0,
            )
        )

    fig.update_layout(
        title="Yearly counts per class",
        xaxis_title="Year",
        yaxis_title="Number of papers",
        hovermode="x unified",
        legend_title_text="class (click to focus)",
        margin=dict(l=60, r=20, t=60, b=60),
    )

    # 自定义 JS：点击某个 legend 后，其它 trace 变灰（降低 opacity）
    # 再次点击同一个 legend：恢复所有 trace
    custom_js = r"""
<script>
(function(){
  function setup() {
    var gd = document.querySelector('.plotly-graph-div');
    if (!gd) return;

    // 当前聚焦的 trace index；null 表示未聚焦
    gd.__focusedTrace = null;

    gd.on('plotly_legendclick', function(e){
      var idx = e.curveNumber;
      var n = gd.data.length;

      var focused = gd.__focusedTrace;
      var nextFocused = (focused === idx) ? null : idx;
      gd.__focusedTrace = nextFocused;

      var opacities = [];
      for (var i=0; i<n; i++){
        if (nextFocused === null) opacities.push(1.0);
        else opacities.push(i === nextFocused ? 1.0 : 0.15);
      }

      Plotly.restyle(gd, {'opacity': opacities});
      return false; // 阻止默认的“隐藏/显示 trace”
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setup);
  } else {
    setup();
  }
})();
</script>
"""

    # 生成 HTML（内联 plotly.js，保证离线可打开；如果文件太大，可改成 include_plotlyjs="cdn"）
    html = pio.to_html(fig, include_plotlyjs=True, full_html=True)
    html = html.replace("</body>", custom_js + "\n</body>")
    html_path.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="paper_classified_results.xlsx", help="Input Excel file")
    ap.add_argument("--output_xlsx", default="paper_classified_summary.xlsx", help="Output Excel summary file")
    ap.add_argument("--output_html", default="class_counts_by_year.html", help="Output interactive HTML plot")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_xlsx = Path(args.output_xlsx)
    out_html = Path(args.output_html)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path.resolve()}")

    df = pd.read_excel(in_path)

    required_cols = ["doi", "Paperid", "title", "cleaned_abstract", "year", "journal", "class"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nFound columns: {list(df.columns)}")

    # cleaning
    df["class"] = df["class"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # (1) 每一类总计多少个
    class_counts = (
        df.groupby("class", dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "class"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # (2) 年份-类别计数 + pivot
    year_class = (
        df.dropna(subset=["year"])
        .groupby(["year", "class"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["year", "class"])
        .reset_index(drop=True)
    )

    pivot = (
        year_class.pivot_table(index="year", columns="class", values="count", fill_value=0, aggfunc="sum")
        .sort_index()
    )

    # (3) 输出交互式 HTML
    build_interactive_html(pivot, out_html)

    # (4) 输出汇总 Excel
    overview = pd.DataFrame(
        {
            "metric": ["num_rows", "num_classes", "min_year", "max_year"],
            "value": [
                int(len(df)),
                int(class_counts.shape[0]),
                int(df["year"].min()) if df["year"].notna().any() else None,
                int(df["year"].max()) if df["year"].notna().any() else None,
            ],
        }
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="overview", index=False)
        class_counts.to_excel(writer, sheet_name="class_counts", index=False)
        year_class.to_excel(writer, sheet_name="year_class_long", index=False)
        pivot.reset_index().to_excel(writer, sheet_name="year_class_pivot", index=False)

    print(
        "Done.\n"
        f"- Summary Excel: {out_xlsx.resolve()}\n"
        f"- Interactive HTML: {out_html.resolve()}\n"
        "Tip: open the HTML in a browser; click legend items to focus/restore."
    )


if __name__ == "__main__":
    main()