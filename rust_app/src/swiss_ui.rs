//! Swiss Monochrome Design System & Spring Motion Engine (`swiss-design` + `hallmark` + `apple-design` + `ui-ux-pro-max`).
//!
//! Design Language:
//! - **Pure White & Black Swiss Grid:** Glare-free Swiss proof paper (`#F5F5F3`), crisp pure white
//!   elevated cards (`#FFFFFF`), architectural `1px` rules (`#DCDCD7`), and deep printer's Ink
//!   black (`#0D0D0D`) with inverted White-on-Black active controls.
//! - **Opacity Hierarchy:** No rainbow clutter or emojis — hierarchy via Ink opacity (`100%`, `70%`, `45%`, `20%`)
//!   plus uniform `1.5px` stroke vector glyphs painted directly via `egui::Painter`.
//! - **60 FPS Motion Physics:** Shared sliding-pill tab indicator (critically-damped spring),
//!   `ease-out-quint` tab reveal, smooth toggle thumb travel, and peak-hold acoustic meters,
//!   with optional Reduce Motion toggle (`apple-design` Motion HIG compliance).

use egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2,
};

// ==============================================================================
// SWISS WHITE & BLACK DESIGN TOKENS
// ==============================================================================

/// Proof-paper canvas background (#F4F4F2)
pub const PAPER: Color32 = Color32::from_rgb(244, 244, 242);
/// Primary elevated white sheet surface (#FFFFFF)
pub const WHITE: Color32 = Color32::from_rgb(255, 255, 255);
/// Subtle recessed surface (#EAEAE6) for tracks, inputs & inactive pills
pub const SURFACE_2: Color32 = Color32::from_rgb(234, 234, 230);
/// Hover tint on light surfaces (#E0E0DB)
pub const HOVER_BG: Color32 = Color32::from_rgb(224, 224, 219);
/// Architectural 1px hairline grid border (#D4D4CE)
pub const RULE: Color32 = Color32::from_rgb(212, 212, 206);
/// Deep Swiss Ink black (#0D0D0D) — primary ink, active pill fill, strong rules
pub const INK: Color32 = Color32::from_rgb(13, 13, 13);
/// Softened Ink for hovered dark buttons (#292927)
pub const INK_HOVER: Color32 = Color32::from_rgb(44, 44, 42);
/// Secondary text (Ink @ 70%)
pub const INK_70: Color32 = Color32::from_rgb(82, 82, 79);
/// Tertiary metadata & ticks (Ink @ 45%)
pub const INK_45: Color32 = Color32::from_rgb(138, 138, 134);
/// Subtle watermark / inactive border (Ink @ 20%)
pub const INK_20: Color32 = Color32::from_rgb(200, 200, 195);

/// Rectilinear Swiss corner radius (2 px on controls, 0–3 px on sheets)
pub const R_CTRL: u8 = 2;
pub const R_CARD: u8 = 2;

// ==============================================================================
// SYSTEM SWISS GROTESK FONT INSTALLER (Bahnschrift / Segoe UI + Consolas)
// ==============================================================================

pub fn install_swiss_fonts_and_visuals(ctx: &egui::Context) {
    // Load crisp built-in Windows geometric/Swiss fonts if present (0 extra binary size!)
    let mut fonts = egui::FontDefinitions::default();
    let prop_candidates = [
        r"C:\Windows\Fonts\seguivar.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\bahnschrift.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ];
    for p in prop_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts
                .font_data
                .insert("swiss_sans".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "swiss_sans".into());
            break;
        }
    }
    let mono_candidates = [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\lucon.ttf"];
    for p in mono_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            fonts
                .font_data
                .insert("swiss_mono".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, "swiss_mono".into());
            break;
        }
    }
    ctx.set_fonts(fonts);

    let mut v = egui::Visuals::light();
    v.panel_fill = PAPER;
    v.window_fill = WHITE;
    v.extreme_bg_color = SURFACE_2;
    v.faint_bg_color = Color32::from_rgb(249, 249, 247);

    v.widgets.noninteractive.bg_fill = WHITE;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, RULE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(R_CTRL);

    v.widgets.inactive.bg_fill = SURFACE_2;
    v.widgets.inactive.weak_bg_fill = SURFACE_2;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, RULE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.inactive.corner_radius = CornerRadius::same(R_CTRL);

    v.widgets.hovered.bg_fill = HOVER_BG;
    v.widgets.hovered.weak_bg_fill = HOVER_BG;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.hovered.corner_radius = CornerRadius::same(R_CTRL);

    v.widgets.active.bg_fill = INK;
    v.widgets.active.weak_bg_fill = INK;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, WHITE);
    v.widgets.active.corner_radius = CornerRadius::same(R_CTRL);

    v.widgets.open.bg_fill = WHITE;
    v.widgets.open.weak_bg_fill = WHITE;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, INK);
    v.widgets.open.corner_radius = CornerRadius::same(R_CTRL);

    v.selection.bg_fill = INK;
    v.selection.stroke = Stroke::new(1.0_f32, WHITE);
    v.window_stroke = Stroke::new(1.0_f32, INK);
    v.window_corner_radius = CornerRadius::same(R_CARD);
    v.popup_shadow = egui::epaint::Shadow {
        offset: [0, 4],
        blur: 12,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(13, 13, 13, 24),
    };
    ctx.set_visuals(v);
}

// ==============================================================================
// SPRING PHYSICS & MOTION ENGINE (Emil Kowalski + Apple Motion Guidelines)
// ==============================================================================

#[inline]
pub fn ease_out_quint(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u * u * u
}

/// Critically-damped 1D spring for smooth interruptible UI motion (tab pill glide, needle sweep).
#[derive(Clone, Copy, Debug)]
pub struct Spring1D {
    pub pos: f32,
    pub vel: f32,
    pub initialized: bool,
}

impl Default for Spring1D {
    fn default() -> Self {
        Self { pos: 0.0, vel: 0.0, initialized: false }
    }
}

impl Spring1D {
    /// Advance spring toward `target` over `dt` seconds. Returns `true` while still moving.
    pub fn step(&mut self, target: f32, dt: f32, stiffness: f32, damping: f32, reduced_motion: bool) -> bool {
        if !self.initialized || reduced_motion {
            self.pos = target;
            self.vel = 0.0;
            self.initialized = true;
            return false;
        }
        let dt_c = dt.clamp(0.001, 0.035);
        // Sub-step once for unconditional numerical stability at high stiffness
        for _ in 0..2 {
            let h = dt_c * 0.5;
            let force = -stiffness * (self.pos - target) - damping * self.vel;
            self.vel += force * h;
            self.pos += self.vel * h;
        }
        if (self.pos - target).abs() < 0.25 && self.vel.abs() < 0.5 {
            self.pos = target;
            self.vel = 0.0;
            false
        } else {
            true
        }
    }
}

// ==============================================================================
// UNIFORM 1.5 PX GEOMETRIC VECTOR ICON LIBRARY (ZERO EMOJIS!)
// ==============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwissIcon {
    Waves3D,     // 5D Surround
    FilmFrame,   // Video Sync
    Crosshair,   // Ear Calibration
    Headphones,  // ANC & Headphones
    Sliders,     // EQ & Mixer
    CpuChip,     // Devices & System
    GridApo,     // VSS APO
    Play,
    Stop,
    Refresh,
    Bolt,
    Scissors,
    Folder,
    Lock,
    Unlock,
    Search,
    Check,
    Close,
    Bluetooth,
    Volume,
}

/// Paint a crisp uniform-stroke monochrome vector glyph at `center`.
pub fn paint_icon(painter: &egui::Painter, center: Pos2, size: f32, icon: SwissIcon, col: Color32) {
    let r = size * 0.42;
    let sw = (size * 0.105).clamp(1.25, 1.8);
    let st = Stroke::new(sw, col);
    let cx = center.x;
    let cy = center.y;

    match icon {
        SwissIcon::Waves3D => {
            painter.circle_stroke(center, r * 0.95, st);
            painter.circle_stroke(center, r * 0.46, st);
            painter.circle_filled(center, r * 0.16, col);
        }
        SwissIcon::FilmFrame => {
            let rect = Rect::from_center_size(center, Vec2::new(r * 2.0, r * 1.55));
            painter.rect_stroke(rect, 1.0, st, egui::StrokeKind::Inside);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(cx - r * 0.22, cy - r * 0.34),
                    Pos2::new(cx - r * 0.22, cy + r * 0.34),
                    Pos2::new(cx + r * 0.36, cy),
                ],
                col,
                Stroke::NONE,
            ));
        }
        SwissIcon::Crosshair => {
            painter.circle_stroke(center, r * 0.72, st);
            painter.line_segment([Pos2::new(cx - r, cy), Pos2::new(cx - r * 0.4, cy)], st);
            painter.line_segment([Pos2::new(cx + r * 0.4, cy), Pos2::new(cx + r, cy)], st);
            painter.line_segment([Pos2::new(cx, cy - r), Pos2::new(cx, cy - r * 0.4)], st);
            painter.line_segment([Pos2::new(cx, cy + r * 0.4), Pos2::new(cx, cy + r)], st);
        }
        SwissIcon::Headphones => {
            // Top headband arc via 7 segments
            let pts: Vec<Pos2> = (0..=6)
                .map(|i| {
                    let a = std::f32::consts::PI + std::f32::consts::PI * (i as f32) / 6.0;
                    Pos2::new(cx + r * 0.78 * a.cos(), cy + r * 0.12 + r * 0.85 * a.sin())
                })
                .collect();
            painter.add(egui::Shape::line(pts, st));
            let cup_l = Rect::from_min_max(Pos2::new(cx - r * 0.95, cy + r * 0.05), Pos2::new(cx - r * 0.48, cy + r * 0.88));
            let cup_r = Rect::from_min_max(Pos2::new(cx + r * 0.48, cy + r * 0.05), Pos2::new(cx + r * 0.95, cy + r * 0.88));
            painter.rect_filled(cup_l, 1.0, col);
            painter.rect_filled(cup_r, 1.0, col);
        }
        SwissIcon::Sliders => {
            for (k, frac) in [(-0.55f32, 0.30f32), (0.0, 0.75), (0.55, 0.45)] {
                let x = cx + k * r;
                painter.line_segment([Pos2::new(x, cy - r * 0.85), Pos2::new(x, cy + r * 0.85)], st);
                let ky = cy - r * 0.6 + r * 1.2 * frac;
                painter.line_segment([Pos2::new(x - r * 0.24, ky), Pos2::new(x + r * 0.24, ky)], Stroke::new(sw * 1.35, col));
            }
        }
        SwissIcon::CpuChip => {
            let core = Rect::from_center_size(center, Vec2::splat(r * 1.25));
            painter.rect_stroke(core, 1.0, st, egui::StrokeKind::Inside);
            painter.rect_filled(Rect::from_center_size(center, Vec2::splat(r * 0.45)), 0.0, col);
            for s in [-0.3, 0.3] {
                painter.line_segment([Pos2::new(cx + s * r, cy - r), Pos2::new(cx + s * r, cy - r * 0.62)], st);
                painter.line_segment([Pos2::new(cx + s * r, cy + r * 0.62), Pos2::new(cx + s * r, cy + r)], st);
                painter.line_segment([Pos2::new(cx - r, cy + s * r), Pos2::new(cx - r * 0.62, cy + s * r)], st);
                painter.line_segment([Pos2::new(cx + r * 0.62, cy + s * r), Pos2::new(cx + r, cy + s * r)], st);
            }
        }
        SwissIcon::GridApo => {
            let box_r = Rect::from_center_size(center, Vec2::splat(r * 1.75));
            painter.rect_stroke(box_r, 1.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(cx, box_r.top()), Pos2::new(cx, box_r.bottom())], st);
            painter.line_segment([Pos2::new(box_r.left(), cy), Pos2::new(box_r.right(), cy)], st);
        }
        SwissIcon::Play => {
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(cx - r * 0.45, cy - r * 0.68),
                    Pos2::new(cx - r * 0.45, cy + r * 0.68),
                    Pos2::new(cx + r * 0.72, cy),
                ],
                col,
                Stroke::NONE,
            ));
        }
        SwissIcon::Stop => {
            painter.rect_filled(Rect::from_center_size(center, Vec2::splat(r * 1.25)), 1.0, col);
        }
        SwissIcon::Refresh => {
            let pts: Vec<Pos2> = (0..=7)
                .map(|i| {
                    let a = -0.35 + 4.7 * (i as f32) / 7.0;
                    Pos2::new(cx + r * 0.78 * a.cos(), cy + r * 0.78 * a.sin())
                })
                .collect();
            painter.add(egui::Shape::line(pts, st));
            let tip = Pos2::new(cx + r * 0.85, cy - r * 0.20);
            painter.line_segment([Pos2::new(tip.x - r * 0.42, tip.y - r * 0.1), tip], st);
            painter.line_segment([Pos2::new(tip.x + r * 0.05, tip.y - r * 0.45), tip], st);
        }
        SwissIcon::Bolt => {
            let pts = vec![
                Pos2::new(cx + r * 0.15, cy - r * 0.9),
                Pos2::new(cx - r * 0.50, cy + r * 0.08),
                Pos2::new(cx + r * 0.05, cy + r * 0.08),
                Pos2::new(cx - r * 0.15, cy + r * 0.9),
                Pos2::new(cx + r * 0.50, cy - r * 0.08),
                Pos2::new(cx - r * 0.05, cy - r * 0.08),
                Pos2::new(cx + r * 0.15, cy - r * 0.9),
            ];
            painter.add(egui::Shape::line(pts, st));
        }
        SwissIcon::Scissors => {
            painter.circle_stroke(Pos2::new(cx - r * 0.52, cy + r * 0.48), r * 0.28, st);
            painter.circle_stroke(Pos2::new(cx - r * 0.52, cy - r * 0.48), r * 0.28, st);
            painter.line_segment([Pos2::new(cx - r * 0.30, cy + r * 0.32), Pos2::new(cx + r * 0.82, cy - r * 0.55)], st);
            painter.line_segment([Pos2::new(cx - r * 0.30, cy - r * 0.32), Pos2::new(cx + r * 0.82, cy + r * 0.55)], st);
        }
        SwissIcon::Folder => {
            let body = Rect::from_min_max(Pos2::new(cx - r * 0.85, cy - r * 0.45), Pos2::new(cx + r * 0.85, cy + r * 0.72));
            painter.rect_stroke(body, 1.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(cx - r * 0.85, cy - r * 0.45), Pos2::new(cx - r * 0.65, cy - r * 0.72)], st);
            painter.line_segment([Pos2::new(cx - r * 0.65, cy - r * 0.72), Pos2::new(cx - r * 0.05, cy - r * 0.72)], st);
            painter.line_segment([Pos2::new(cx - r * 0.05, cy - r * 0.72), Pos2::new(cx + r * 0.15, cy - r * 0.45)], st);
        }
        SwissIcon::Lock | SwissIcon::Unlock => {
            let body = Rect::from_min_max(Pos2::new(cx - r * 0.62, cy - r * 0.08), Pos2::new(cx + r * 0.62, cy + r * 0.82));
            painter.rect_stroke(body, 1.0, st, egui::StrokeKind::Inside);
            let off = if icon == SwissIcon::Unlock { r * 0.22 } else { 0.0 };
            painter.line_segment([Pos2::new(cx - r * 0.38, cy - r * 0.08), Pos2::new(cx - r * 0.38, cy - r * 0.68 - off)], st);
            painter.line_segment([Pos2::new(cx - r * 0.38, cy - r * 0.68 - off), Pos2::new(cx + r * 0.38, cy - r * 0.68 - off)], st);
            if icon == SwissIcon::Lock {
                painter.line_segment([Pos2::new(cx + r * 0.38, cy - r * 0.68), Pos2::new(cx + r * 0.38, cy - r * 0.08)], st);
            }
        }
        SwissIcon::Search => {
            let c = Pos2::new(cx - r * 0.18, cy - r * 0.18);
            painter.circle_stroke(c, r * 0.56, st);
            painter.line_segment([Pos2::new(cx + r * 0.22, cy + r * 0.22), Pos2::new(cx + r * 0.82, cy + r * 0.82)], st);
        }
        SwissIcon::Check => {
            painter.line_segment([Pos2::new(cx - r * 0.68, cy + r * 0.05), Pos2::new(cx - r * 0.15, cy + r * 0.58)], st);
            painter.line_segment([Pos2::new(cx - r * 0.15, cy + r * 0.58), Pos2::new(cx + r * 0.72, cy - r * 0.52)], st);
        }
        SwissIcon::Close => {
            painter.line_segment([Pos2::new(cx - r * 0.6, cy - r * 0.6), Pos2::new(cx + r * 0.6, cy + r * 0.6)], st);
            painter.line_segment([Pos2::new(cx + r * 0.6, cy - r * 0.6), Pos2::new(cx - r * 0.6, cy + r * 0.6)], st);
        }
        SwissIcon::Bluetooth => {
            let pts = vec![
                Pos2::new(cx - r * 0.35, cy - r * 0.42),
                Pos2::new(cx + r * 0.42, cy + r * 0.42),
                Pos2::new(cx, cy + r * 0.85),
                Pos2::new(cx, cy - r * 0.85),
                Pos2::new(cx + r * 0.42, cy - r * 0.42),
                Pos2::new(cx - r * 0.35, cy + r * 0.42),
            ];
            painter.add(egui::Shape::line(pts, st));
        }
        SwissIcon::Volume => {
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(cx - r * 0.75, cy - r * 0.25),
                    Pos2::new(cx - r * 0.35, cy - r * 0.25),
                    Pos2::new(cx + r * 0.10, cy - r * 0.65),
                    Pos2::new(cx + r * 0.10, cy + r * 0.65),
                    Pos2::new(cx - r * 0.35, cy + r * 0.25),
                    Pos2::new(cx - r * 0.75, cy + r * 0.25),
                ],
                col,
                Stroke::NONE,
            ));
            painter.line_segment([Pos2::new(cx + r * 0.48, cy - r * 0.32), Pos2::new(cx + r * 0.48, cy + r * 0.32)], st);
            painter.line_segment([Pos2::new(cx + r * 0.80, cy - r * 0.56), Pos2::new(cx + r * 0.80, cy + r * 0.56)], st);
        }
    }
}

// ==============================================================================
// SWISS BESPOKE CARDS, ANIMATED TOGGLES, BUTTONS & MONOCHROME BARS
// ==============================================================================

pub fn swiss_card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(WHITE)
        .stroke(Stroke::new(1.0_f32, RULE))
        .corner_radius(CornerRadius::same(R_CARD))
        .inner_margin(egui::Margin::same(14))
}

/// Swiss typographic section header with tabular index (`01`, `02`, ...) + thin Ink top rule.
pub fn section_heading(ui: &mut Ui, index: &str, title: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(index).monospace().size(10.0).color(INK_45));
        ui.add_space(4.0);
        ui.label(RichText::new(title).strong().size(12.0).color(INK));
    });
    ui.add_space(4.0);
}

/// Clean Swiss animated rectilinear toggle switch (Black ON / Paper OFF, smooth thumb glide!).
pub fn swiss_toggle(ui: &mut Ui, val: &mut bool, label: &str) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let desired = Vec2::new(34.0, 18.0);
        let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
        if resp.clicked() {
            *val = !*val;
            changed = true;
        }
        let anim_t = ui.ctx().animate_bool_with_time(resp.id, *val, 0.16);
        let p = ui.painter();
        let track_bg = lerp_color(SURFACE_2, INK, anim_t);
        let border_col = if resp.hovered() { INK } else { lerp_color(RULE, INK, anim_t) };
        p.rect_filled(rect, R_CTRL as f32, track_bg);
        p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, border_col), egui::StrokeKind::Inside);

        let thumb_w = 12.0f32;
        let pad = 3.0f32;
        let x0 = rect.left() + pad + (rect.width() - thumb_w - 2.0 * pad) * anim_t;
        let thumb_r = Rect::from_min_size(Pos2::new(x0, rect.top() + pad), Vec2::new(thumb_w, rect.height() - 2.0 * pad));
        let thumb_col = lerp_color(INK, WHITE, anim_t);
        p.rect_filled(thumb_r, 1.0, thumb_col);

        let lbl_resp = ui.add(
            egui::Label::new(
                RichText::new(label)
                    .size(11.2)
                    .color(if *val { INK } else { INK_70 }),
            )
            .sense(Sense::click()),
        );
        if lbl_resp.clicked() {
            *val = !*val;
            changed = true;
        }
    });
    changed
}

/// Monochrome high-contrast progress / level bar with smooth animated needle.
pub fn swiss_bar(ui: &mut Ui, fraction: f32, height: f32, id_salt: impl std::hash::Hash) {
    let w = ui.available_width().max(32.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let id = ui.make_persistent_id(id_salt);
    let anim = ui.ctx().animate_value_with_time(id, fraction.clamp(0.0, 1.0), 0.08);
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 1.0, SURFACE_2);
    p.rect_stroke(rect, 1.0, Stroke::new(1.0_f32, INK_20), egui::StrokeKind::Inside);
    if anim > 0.005 {
        let fill_w = (rect.width() * anim).max(2.0);
        p.rect_filled(Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height())), 1.0, INK);
    }
}

/// Primary filled Ink button (Black background, White text) or Secondary White-on-Ink outline button.
pub fn swiss_button<'a>(
    ui: &mut Ui,
    text: &str,
    icon: Option<SwissIcon>,
    primary: bool,
    min_size: Vec2,
) -> egui::Response {
    let w = min_size.x.max(1.0);
    let h = min_size.y.max(26.0);
    let font = FontId::proportional(11.2);
    let txt_galley = ui.painter().layout_no_wrap(text.to_string(), font, WHITE);
    let icon_pad = if icon.is_some() { 18.0 } else { 0.0 };
    let need_w = (txt_galley.size().x + icon_pad + 22.0).max(w);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(need_w, h), Sense::click());

    let hover_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), resp.hovered(), 0.12);
    let (bg, border, fg) = if primary {
        (lerp_color(INK, INK_HOVER, hover_t), INK, WHITE)
    } else {
        (lerp_color(WHITE, SURFACE_2, hover_t), lerp_color(RULE, INK, hover_t), INK)
    };

    let draw_rect = if resp.is_pointer_button_down_on() {
        rect.shrink(0.6)
    } else {
        rect
    };

    let p = ui.painter();
    p.rect_filled(draw_rect, R_CTRL as f32, bg);
    p.rect_stroke(draw_rect, R_CTRL as f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);

    let content_w = txt_galley.size().x + icon_pad;
    let start_x = draw_rect.center().x - content_w * 0.5;
    if let Some(ic) = icon {
        paint_icon(p, Pos2::new(start_x + 6.0, draw_rect.center().y), 12.0, ic, fg);
    }
    let tx = start_x + icon_pad;
    p.text(
        Pos2::new(tx, draw_rect.center().y),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(if primary { 11.4 } else { 11.0 }),
        fg,
    );
    resp
}

/// Selectable Swiss pill chip (Solid Ink + White text when selected, Surface_2 + Ink when unselected).
pub fn swiss_pill(ui: &mut Ui, text: &str, selected: bool, min_h: f32) -> egui::Response {
    let font = FontId::proportional(10.6);
    let galley = ui.painter().layout_no_wrap(text.to_string(), font.clone(), INK);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(galley.size().x + 18.0, min_h.max(22.0)), Sense::click());
    let hov = ui.ctx().animate_bool_with_time(resp.id.with("p"), resp.hovered(), 0.12);
    let sel_t = ui.ctx().animate_bool_with_time(resp.id.with("s"), selected, 0.14);
    let bg = lerp_color(lerp_color(SURFACE_2, HOVER_BG, hov), INK, sel_t);
    let border = lerp_color(lerp_color(RULE, INK, hov), INK, sel_t);
    let fg = lerp_color(INK, WHITE, sel_t);

    let p = ui.painter();
    p.rect_filled(rect, R_CTRL as f32, bg);
    p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    p.text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    resp
}

/// Precision Swiss architectural hardware fader row:
/// `[Label]  [─────█─────]  [Value (tabular mono)]`
pub fn swiss_slider_row(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    val_text: &str,
    label_w: f32,
) -> bool {
    let mut changed = false;
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-6);

    ui.horizontal(|ui| {
        if !label.is_empty() {
            ui.add_sized([label_w, 18.0], egui::Label::new(RichText::new(label).size(11.0).color(INK)));
        }
        let val_w = if val_text.is_empty() { 0.0 } else { 62.0 };
        let track_w = (ui.available_width() - val_w - 6.0).max(60.0);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(track_w, 18.0), Sense::click_and_drag());

        if resp.clicked() || resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rect.left() - 4.0) / (rect.width() - 8.0).max(1.0)).clamp(0.0, 1.0);
                *val = min_v + t * span;
                changed = true;
            }
        }

        let frac = ((*val - min_v) / span).clamp(0.0, 1.0);
        let p = ui.painter();
        let track_y = rect.center().y;
        let x_left = rect.left() + 4.0;
        let x_right = rect.right() - 4.0;
        let x_knob = x_left + (x_right - x_left) * frac;

        // Track background + active Ink fill
        p.line_segment([Pos2::new(x_left, track_y), Pos2::new(x_right, track_y)], Stroke::new(2.0_f32, RULE));
        p.line_segment([Pos2::new(x_left, track_y), Pos2::new(x_knob, track_y)], Stroke::new(2.5_f32, INK));

        // Precision rectangular fader cap (expands subtly on hover/drag!)
        let active_t = ui.ctx().animate_bool_with_time(resp.id, resp.hovered() || resp.dragged(), 0.10);
        let kw = 7.0 + 1.5 * active_t;
        let kh = 13.0 + 1.5 * active_t;
        let knob_r = Rect::from_center_size(Pos2::new(x_knob, track_y), Vec2::new(kw, kh));
        p.rect_filled(knob_r, 1.0, WHITE);
        p.rect_stroke(knob_r, 1.0, Stroke::new(1.4_f32, INK), egui::StrokeKind::Inside);
        // Center hair tick on fader cap
        p.line_segment(
            [Pos2::new(x_knob, track_y - kh * 0.25), Pos2::new(x_knob, track_y + kh * 0.25)],
            Stroke::new(1.0_f32, INK),
        );

        if !val_text.is_empty() {
            ui.add_sized([val_w, 18.0], egui::Label::new(RichText::new(val_text).monospace().size(10.5).color(INK)));
        }
    });
    changed
}

#[inline]
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let k = t.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * k).round() as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * k).round() as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * k).round() as u8,
        (a.a() as f32 + (b.a() as f32 - a.a() as f32) * k).round() as u8,
    )
}
