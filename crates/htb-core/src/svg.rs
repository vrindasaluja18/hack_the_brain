//! Minimal dependency-free SVG plotting used for the figures.
//!
//! SVG was chosen over a raster backend so that the figures are deterministic,
//! vector-sharp and reproducible without system fonts.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub const PALETTE: [&str; 8] = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#e377c2",
];

#[derive(Clone, Debug)]
pub struct Series {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub color: String,
    pub width: f64,
    pub dots: bool,
    pub label: String,
    pub dashed: bool,
}

impl Series {
    pub fn line(
        xs: Vec<f64>,
        ys: Vec<f64>,
        label: impl Into<String>,
        color: impl Into<String>,
    ) -> Self {
        Self {
            xs,
            ys,
            color: color.into(),
            width: 1.8,
            dots: false,
            label: label.into(),
            dashed: false,
        }
    }

    pub fn dots(
        xs: Vec<f64>,
        ys: Vec<f64>,
        label: impl Into<String>,
        color: impl Into<String>,
    ) -> Self {
        Self {
            xs,
            ys,
            color: color.into(),
            width: 1.0,
            dots: true,
            label: label.into(),
            dashed: false,
        }
    }
}

pub struct Plot {
    pub width: f64,
    pub height: f64,
    pub title: String,
    pub xlabel: String,
    pub ylabel: String,
    pub series: Vec<Series>,
    pub hlines: Vec<(f64, String, f64)>,
    pub vlines: Vec<(f64, String, f64)>,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub legend: bool,
}

impl Plot {
    pub fn new(
        title: impl Into<String>,
        xlabel: impl Into<String>,
        ylabel: impl Into<String>,
    ) -> Self {
        Self {
            width: 760.0,
            height: 460.0,
            title: title.into(),
            xlabel: xlabel.into(),
            ylabel: ylabel.into(),
            series: Vec::new(),
            hlines: Vec::new(),
            vlines: Vec::new(),
            xlim: None,
            ylim: None,
            legend: true,
        }
    }

    pub fn add(&mut self, s: Series) -> &mut Self {
        self.series.push(s);
        self
    }

    pub fn add_line(&mut self, xs: Vec<f64>, ys: Vec<f64>, label: &str, color: &str) -> &mut Self {
        self.add(Series::line(xs, ys, label, color))
    }

    pub fn add_dots(&mut self, xs: Vec<f64>, ys: Vec<f64>, label: &str, color: &str) -> &mut Self {
        self.add(Series::dots(xs, ys, label, color))
    }

    pub fn hline(&mut self, y: f64, color: &str, width: f64) -> &mut Self {
        self.hlines.push((y, color.to_string(), width));
        self
    }

    pub fn vline(&mut self, x: f64, color: &str, width: f64) -> &mut Self {
        self.vlines.push((x, color.to_string(), width));
        self
    }

    pub fn xlim(mut self, lo: f64, hi: f64) -> Self {
        self.xlim = Some((lo, hi));
        self
    }

    pub fn ylim(mut self, lo: f64, hi: f64) -> Self {
        self.ylim = Some((lo, hi));
        self
    }

    pub fn render(&self) -> String {
        let (xmin, xmax) = self.data_x_range();
        let (ymin, ymax) = self.data_y_range();
        let pad_l = 78.0;
        let pad_r = if self.legend && !self.series.is_empty() {
            150.0
        } else {
            24.0
        };
        let pad_t = 48.0;
        let pad_b = 62.0;
        let plot_w = (self.width - pad_l - pad_r).max(40.0);
        let plot_h = (self.height - pad_t - pad_b).max(40.0);
        let map_x = |x: f64| pad_l + (x - xmin) / (xmax - xmin) * plot_w;
        let map_y = |y: f64| pad_t + (ymax - y) / (ymax - ymin) * plot_h;

        let mut s = String::new();
        let _ = write!(
            s,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">
<rect width="100%" height="100%" fill="white"/>
"#,
            w = self.width,
            h = self.height
        );
        // Title and axis labels.
        let _ = write!(
            s,
            r#"<text x="{x:.1}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill='#222'>{t}</text>
<text x="{cx:.1}" y="{cy:.1}" text-anchor="middle" font-size="13" fill='#333'>{xl}</text>
<text x="18" y="{cy2:.1}" text-anchor="middle" font-size="13" fill='#333' transform="rotate(-90 18 {cy2:.1})">{yl}</text>
"#,
            x = pad_l + plot_w / 2.0,
            t = escape(&self.title),
            cx = pad_l + plot_w / 2.0,
            cy = self.height - 14.0,
            xl = escape(&self.xlabel),
            cy2 = pad_t + plot_h / 2.0,
            yl = escape(&self.ylabel),
        );

        // Ticks and grid.
        let xticks = nice_ticks(xmin, xmax, 7);
        let yticks = nice_ticks(ymin, ymax, 6);
        for t in &xticks {
            if *t < xmin - 1e-12 || *t > xmax + 1e-12 {
                continue;
            }
            let x = map_x(*t);
            let _ = write!(
                s,
                r#"<line x1="{x:.1}" y1="{y0:.1}" x2="{x:.1}" y2="{y1:.1}" stroke='#e8e8e8' stroke-width="1"/>
<line x1="{x:.1}" y1="{y1:.1}" x2="{x:.1}" y2="{y1p:.1}" stroke='#555' stroke-width="1"/>
<text x="{x:.1}" y="{yl:.1}" text-anchor="middle" font-size="11" fill='#333'>{lbl}</text>
"#,
                y0 = pad_t,
                y1 = pad_t + plot_h,
                y1p = pad_t + plot_h + 5.0,
                yl = pad_t + plot_h + 18.0,
                lbl = fmt_tick(*t)
            );
        }
        for t in &yticks {
            if *t < ymin - 1e-12 || *t > ymax + 1e-12 {
                continue;
            }
            let y = map_y(*t);
            let _ = write!(
                s,
                r#"<line x1="{x0:.1}" y1="{y:.1}" x2="{x1:.1}" y2="{y:.1}" stroke='#e8e8e8' stroke-width="1"/>
<line x1="{x1:.1}" y1="{y:.1}" x2="{x1p:.1}" y2="{y:.1}" stroke='#555' stroke-width="1"/>
<text x="{xl:.1}" y="{yl:.1}" text-anchor="end" font-size="11" fill='#333'>{lbl}</text>
"#,
                x0 = pad_l,
                x1 = pad_l + plot_w,
                x1p = pad_l - 5.0,
                xl = pad_l - 9.0,
                yl = y + 4.0,
                lbl = fmt_tick(*t)
            );
        }
        // Plot frame.
        let _ = writeln!(
            s,
            r#"<rect x="{x:.1}" y="{y:.1}" width="{w:.1}" height="{h:.1}" fill="none" stroke='#555' stroke-width="1.2"/>"#,
            x = pad_l,
            y = pad_t,
            w = plot_w,
            h = plot_h
        );

        // Reference lines.
        for (y, color, width) in &self.hlines {
            let yy = map_y(*y);
            let _ = write!(
                s,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{}" stroke-dasharray="6 4"/>"#,
                pad_l,
                yy,
                pad_l + plot_w,
                yy,
                color,
                width
            );
        }
        for (x, color, width) in &self.vlines {
            let xx = map_x(*x);
            let _ = write!(
                s,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{}" stroke-dasharray="6 4"/>"#,
                xx,
                pad_t,
                xx,
                pad_t + plot_h,
                color,
                width
            );
        }

        // Series, clipped to the axes.
        let _ = write!(
            s,
            r#"<clipPath id="plotclip"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/></clipPath>
<g clip-path="url(#plotclip)">"#,
            pad_l, pad_t, plot_w, plot_h
        );
        for series in &self.series {
            if series.dots {
                for (x, y) in series.xs.iter().zip(series.ys.iter()) {
                    if !x.is_finite() || !y.is_finite() {
                        continue;
                    }
                    let _ = write!(
                        s,
                        r#"<circle cx="{:.1}" cy="{:.1}" r="2.2" fill="{}" fill-opacity="0.85"/>"#,
                        map_x(*x),
                        map_y(*y),
                        series.color
                    );
                }
            } else {
                let mut path = String::new();
                let mut pen_down = false;
                for (x, y) in series.xs.iter().zip(series.ys.iter()) {
                    if !x.is_finite() || !y.is_finite() {
                        pen_down = false;
                        continue;
                    }
                    if pen_down {
                        let _ = write!(path, " L{:.2},{:.2}", map_x(*x), map_y(*y));
                    } else {
                        let _ = write!(path, "M{:.2},{:.2}", map_x(*x), map_y(*y));
                        pen_down = true;
                    }
                }
                if !path.is_empty() {
                    let dash = if series.dashed {
                        r#" stroke-dasharray="5 4""#
                    } else {
                        ""
                    };
                    let _ = write!(
                        s,
                        r#"<path d="{}" fill="none" stroke="{}" stroke-width="{:.2}"{} stroke-linejoin="round"/>"#,
                        path, series.color, series.width, dash
                    );
                }
            }
        }
        let _ = writeln!(s, "</g>");

        // Legend.
        if self.legend && !self.series.is_empty() {
            let mut y = pad_t + 6.0;
            let x = pad_l + plot_w + 14.0;
            for series in &self.series {
                if series.label.is_empty() {
                    continue;
                }
                let _ = write!(
                    s,
                    r#"<line x1="{x:.1}" y1="{y:.1}" x2="{x2:.1}" y2="{y:.1}" stroke="{}" stroke-width="2.4"/>
<text x="{tx:.1}" y="{ty:.1}" font-size="11" fill='#333'>{lbl}</text>
"#,
                    series.color,
                    x2 = x + 20.0,
                    tx = x + 26.0,
                    ty = y + 4.0,
                    lbl = escape(&truncate(&series.label, 22))
                );
                y += 18.0;
                if y > pad_t + plot_h - 6.0 {
                    break;
                }
            }
        }
        let _ = writeln!(s, "</svg>");
        s
    }

    fn data_x_range(&self) -> (f64, f64) {
        if let Some((a, b)) = self.xlim {
            return normalize_range(a, b);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for s in &self.series {
            for x in &s.xs {
                if x.is_finite() {
                    lo = lo.min(*x);
                    hi = hi.max(*x);
                }
            }
        }
        for (x, _, _) in &self.vlines {
            lo = lo.min(*x);
            hi = hi.max(*x);
        }
        if !lo.is_finite() || !hi.is_finite() {
            return (0.0, 1.0);
        }
        normalize_range(lo, hi)
    }

    fn data_y_range(&self) -> (f64, f64) {
        if let Some((a, b)) = self.ylim {
            return normalize_range(a, b);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for s in &self.series {
            for y in &s.ys {
                if y.is_finite() {
                    lo = lo.min(*y);
                    hi = hi.max(*y);
                }
            }
        }
        for (y, _, _) in &self.hlines {
            lo = lo.min(*y);
            hi = hi.max(*y);
        }
        if !lo.is_finite() || !hi.is_finite() {
            return (0.0, 1.0);
        }
        normalize_range(lo, hi)
    }
}

fn normalize_range(lo: f64, hi: f64) -> (f64, f64) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if (hi - lo).abs() < 1e-12 {
        let pad = lo.abs().max(1.0) * 0.1;
        return (lo - pad, hi + pad);
    }
    let pad = (hi - lo) * 0.05;
    (lo - pad, hi + pad)
}

fn nice_num(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 1.0;
    }
    let exp = x.log10().floor();
    let base = 10f64.powf(exp);
    let f = x / base;
    let nf = if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    nf * base
}

pub fn nice_ticks(min: f64, max: f64, target: usize) -> Vec<f64> {
    if !min.is_finite() || !max.is_finite() || (max - min).abs() < 1e-15 {
        return vec![min];
    }
    let step = nice_num((max - min) / (target.max(2) - 1) as f64);
    let start = (min / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut v = start;
    while v <= max + step * 1e-9 {
        ticks.push(v);
        v += step;
        if ticks.len() > 1000 {
            break;
        }
    }
    ticks
}

fn fmt_tick(v: f64) -> String {
    if v.abs() < 1e-12 {
        "0".to_string()
    } else if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.1e}")
    } else if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let t: String = s.chars().take(n - 1).collect();
        format!("{t}…")
    }
}

pub fn write_svg(path: &Path, svg: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, svg)
}

/// Render a categorical bar chart.
pub fn bar_chart(
    title: &str,
    ylabel: &str,
    labels: &[String],
    values: &[f64],
    color: &str,
) -> String {
    let width = 760.0;
    let height = 430.0;
    let pad_l = 78.0;
    let pad_r = 24.0;
    let pad_t = 48.0;
    let pad_b = 78.0;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let n = values.len().max(1);
    let ymax = values.iter().cloned().fold(0.0_f64, f64::max).max(1e-9) * 1.15;
    let map_y = |y: f64| pad_t + (ymax - y) / ymax * plot_h;
    let mut s = String::new();
    let _ = write!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">
<rect width="100%" height="100%" fill="white"/>
<text x="{tx:.1}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill='#222'>{title}</text>
<text x="18" y="{cy:.1}" text-anchor="middle" font-size="13" fill='#333' transform="rotate(-90 18 {cy:.1})">{ylabel}</text>
"#,
        tx = pad_l + plot_w / 2.0,
        cy = pad_t + plot_h / 2.0,
        title = escape(title),
        ylabel = escape(ylabel),
    );
    for t in nice_ticks(0.0, ymax, 6) {
        let y = map_y(t);
        let _ = write!(
            s,
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke='#e8e8e8' stroke-width="1"/>
<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="11" fill='#333'>{}</text>
"#,
            pad_l,
            y,
            pad_l + plot_w,
            y,
            pad_l - 9.0,
            y + 4.0,
            fmt_tick(t)
        );
    }
    let slot = plot_w / n as f64;
    let bar_w = (slot * 0.62).min(70.0);
    for (i, v) in values.iter().enumerate() {
        let cx = pad_l + slot * (i as f64 + 0.5);
        let y = map_y(*v);
        let _ = write!(
            s,
            r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}" fill-opacity="0.85"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11" fill='#222'>{}</text>
<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="10" fill='#444'>{}</text>
"#,
            cx - bar_w / 2.0,
            y,
            bar_w,
            pad_t + plot_h - y,
            color,
            cx,
            y - 6.0,
            fmt_tick(*v),
            cx,
            pad_t + plot_h + 18.0,
            escape(&truncate(
                labels.get(i).map(|s| s.as_str()).unwrap_or(""),
                12
            ))
        );
    }
    let _ = write!(
        s,
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke='#555' stroke-width="1.2"/>
</svg>
"#,
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );
    s
}

/// Build a simple HTML index embedding the given SVG files.
pub fn write_html_index(
    path: &Path,
    title: &str,
    sections: &[(String, Vec<String>)],
) -> std::io::Result<()> {
    let mut html = String::new();
    html.push_str(&format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{}</title><style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}}h1{{border-bottom:2px solid #ddd;padding-bottom:.4rem}}h2{{margin-top:2rem}}figure{{margin:1rem 0}}img{{max-width:100%;border:1px solid #eee}}code{{background:#f4f4f4;padding:.1rem .3rem;border-radius:3px}}</style></head><body>",
        escape(title)
    ));
    html.push_str(&format!("<h1>{}</h1>", escape(title)));
    for (heading, files) in sections {
        html.push_str(&format!("<h2>{}</h2>", escape(heading)));
        for f in files {
            html.push_str(&format!(
                "<figure><img src=\"{}\" alt=\"{}\"><figcaption><code>{}</code></figcaption></figure>",
                escape(f),
                escape(f),
                escape(f)
            ));
        }
    }
    html.push_str("</body></html>");
    write_text(path, &html)
}

pub fn write_text(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_cover_the_range() {
        let ticks = nice_ticks(0.0, 10.0, 6);
        assert!(ticks.first().unwrap() >= &-1e-9);
        assert!(*ticks.last().unwrap() <= 10.0 + 1e-9);
        assert!(ticks.len() >= 3);
    }

    #[test]
    fn svg_contains_series_and_escapes_title() {
        let mut p = Plot::new("a < b", "x", "y");
        p.add_line(vec![0.0, 1.0], vec![0.0, 1.0], "line & more", PALETTE[0]);
        let svg = p.render();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("a &lt; b"));
        assert!(svg.contains("line &amp; more"));
        assert!(svg.contains("<path"));
    }

    #[test]
    fn degenerate_ranges_do_not_panic() {
        let mut p = Plot::new("flat", "x", "y");
        p.add_line(vec![1.0, 1.0], vec![2.0, 2.0], "flat", PALETTE[1]);
        let svg = p.render();
        assert!(svg.contains("<svg"));
    }
}
