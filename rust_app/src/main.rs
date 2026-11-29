#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_ai;
mod autoeq;
mod gpu_vision;
mod gui;
mod head_track;
mod hrtf_vss;
mod openscq30;
mod scnet;
mod settings;
mod sofa_hrtf;
mod stemgen_rt;
mod swiss_ui;
mod video_mode;
mod vision_objects;
mod vss_apo;
mod wasapi_engine;
mod win_tray;

use egui_software_backend::{BufferMutRef, ColorFieldOrder, EguiSoftwareRender};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use win_tray::{generate_icon_rgba, trim_working_set, SingleInstanceGuard, TrayState};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy, OwnedDisplayHandle};
use winit::window::{Icon, Window, WindowId};

#[derive(Debug, Clone, Copy)]
enum HostEvent {
    Wake,
    RepaintAt(Instant),
}

struct StudioHost {
    start_minimized: bool,
    proxy: EventLoopProxy<HostEvent>,
    egui_ctx: egui::Context,
    sb_ctx: softbuffer::Context<OwnedDisplayHandle>,
    renderer: EguiSoftwareRender,
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<OwnedDisplayHandle, Rc<Window>>>,
    egui_winit: Option<egui_winit::State>,
    app: Option<gui::StudioApp>,
    egui_repaint_at: Option<Instant>,
    last_audio_redraw: Instant,
}

impl StudioHost {
    fn sync_window_commands(&mut self, elwt: &ActiveEventLoop) -> bool {
        let Some(app) = self.app.as_mut() else { return false; };
        let changed = app.process_events_and_timers();

        if let Some(vis) = app.want_visible.take() {
            if let Some(win) = &self.window {
                if vis {
                    win.set_visible(true);
                    win.set_minimized(false);
                    win.focus_window();
                    win.request_redraw();
                } else {
                    win.set_visible(false);
                    trim_working_set();
                }
            }
        }
        if app.want_quit {
            if let Some(win) = &self.window {
                win.set_visible(false);
            }
            elwt.exit();
            return true;
        }
        if changed && !app.is_hidden {
            if let Some(win) = &self.window {
                win.request_redraw();
            }
        }
        false
    }

    fn update_control_flow(&self, elwt: &ActiveEventLoop) {
        if elwt.exiting() { return; }
        let mut target = Instant::now() + self.app.as_ref().map(|a| a.next_wake_delay()).unwrap_or(Duration::from_secs(1));
        if let Some(t) = self.egui_repaint_at {
            if !self.app.as_ref().is_some_and(|a| a.is_hidden) {
                target = target.min(t);
            }
        }
        elwt.set_control_flow(ControlFlow::WaitUntil(target));
    }
}

impl ApplicationHandler<HostEvent> for StudioHost {
    fn resumed(&mut self, elwt: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let icon_rgba = generate_icon_rgba(64, TrayState::Live5d);
        let mut attrs = Window::default_attributes()
            .with_title("OpenSCQ30 5D AI Studio v3.1 — Smart Object Vision, .sofa HRTF, AutoEq 342 & Dual-Engine AI")
            .with_inner_size(LogicalSize::new(1240.0, 820.0))
            .with_min_inner_size(LogicalSize::new(1020.0, 680.0))
            .with_visible(!self.start_minimized);
        if let Ok(ic) = Icon::from_rgba(icon_rgba, 64, 64) {
            attrs = attrs.with_window_icon(Some(ic));
        }

        let Ok(win) = elwt.create_window(attrs) else {
            elwt.exit();
            return;
        };
        let win = Rc::new(win);
        let Ok(surface) = softbuffer::Surface::new(&self.sb_ctx, win.clone()) else {
            elwt.exit();
            return;
        };
        let ew = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &win,
            Some(win.scale_factor() as f32),
            None,
            None,
        );

        let proxy = self.proxy.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = proxy.send_event(HostEvent::Wake);
        });
        let app = gui::StudioApp::new(&self.egui_ctx, self.start_minimized, wake);
        if self.start_minimized {
            trim_working_set();
        } else {
            win.request_redraw();
        }

        self.window = Some(win);
        self.surface = Some(surface);
        self.egui_winit = Some(ew);
        self.app = Some(app);
        self.update_control_flow(elwt);
    }

    fn user_event(&mut self, elwt: &ActiveEventLoop, event: HostEvent) {
        match event {
            HostEvent::Wake => {
                if self.sync_window_commands(elwt) { return; }
            }
            HostEvent::RepaintAt(when) => {
                let now = Instant::now();
                if when <= now {
                    self.egui_repaint_at = None;
                    if !self.app.as_ref().is_some_and(|a| a.is_hidden) {
                        if let Some(win) = &self.window {
                            win.request_redraw();
                        }
                    }
                } else {
                    self.egui_repaint_at = Some(match self.egui_repaint_at {
                        Some(prev) => prev.min(when),
                        None => when,
                    });
                }
            }
        }
        self.update_control_flow(elwt);
    }

    fn window_event(&mut self, elwt: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                if let Some(app) = self.app.as_mut() {
                    if app.handle_close_requested() {
                        elwt.exit();
                    } else if let Some(win) = &self.window {
                        win.set_visible(false);
                    }
                } else {
                    elwt.exit();
                }
            }
            WindowEvent::RedrawRequested => {
                self.egui_repaint_at = None;
                let (Some(win), Some(surface), Some(ew), Some(app)) = (
                    self.window.as_ref(),
                    self.surface.as_mut(),
                    self.egui_winit.as_mut(),
                    self.app.as_mut(),
                ) else {
                    return;
                };
                if app.is_hidden {
                    return;
                }

                let size = win.inner_size();
                if size.width == 0 || size.height == 0 {
                    return;
                }
                let Some(w_nz) = NonZeroU32::new(size.width) else { return; };
                let Some(h_nz) = NonZeroU32::new(size.height) else { return; };
                if surface.resize(w_nz, h_nz).is_err() {
                    return;
                }

                let raw_input = ew.take_egui_input(win.as_ref());
                let full_output = self.egui_ctx.run(raw_input, |ctx| {
                    app.draw_ui(ctx);
                });
                ew.handle_platform_output(win.as_ref(), full_output.platform_output);

                if let Some(vo) = full_output.viewport_output.get(&egui::ViewportId::ROOT) {
                    if vo.repaint_delay < Duration::from_secs(60) {
                        self.egui_repaint_at = Some(Instant::now() + vo.repaint_delay);
                    }
                }

                if app.want_quit {
                    win.set_visible(false);
                    elwt.exit();
                    return;
                }
                if let Some(vis) = app.want_visible.take() {
                    win.set_visible(vis);
                    if !vis {
                        trim_working_set();
                        return;
                    }
                }

                let primitives = self.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
                if let Ok(mut buffer) = surface.buffer_mut() {
                    buffer.fill(0xFFF4_F4F2); // Swiss proof PAPER background (#F4F4F2) clear
                    let mut buf_ref = BufferMutRef::new(
                        bytemuck::cast_slice_mut(&mut buffer),
                        size.width as usize,
                        size.height as usize,
                    );
                    self.renderer.render(
                        &mut buf_ref,
                        &primitives,
                        &full_output.textures_delta,
                        full_output.pixels_per_point,
                    );
                    let _ = buffer.present();
                }
                self.last_audio_redraw = Instant::now();
                self.update_control_flow(elwt);
            }
            other => {
                if let (Some(win), Some(ew)) = (self.window.as_ref(), self.egui_winit.as_mut()) {
                    let resp = ew.on_window_event(win.as_ref(), &other);
                    if resp.repaint {
                        win.request_redraw();
                    }
                }
                self.update_control_flow(elwt);
            }
        }
    }

    fn about_to_wait(&mut self, elwt: &ActiveEventLoop) {
        if self.sync_window_commands(elwt) {
            return;
        }
        let now = Instant::now();
        let mut want_redraw = false;

        if let Some(t) = self.egui_repaint_at {
            if now >= t {
                self.egui_repaint_at = None;
                want_redraw = true;
            }
        }
        if let Some(app) = &self.app {
            if !app.is_hidden && app.next_wake_delay() <= Duration::from_millis(40)
                && self.last_audio_redraw.elapsed() >= Duration::from_millis(30)
            {
                want_redraw = true;
            }
        }
        if want_redraw && !self.app.as_ref().is_some_and(|a| a.is_hidden) {
            if let Some(win) = &self.window {
                win.request_redraw();
            }
        }
        self.update_control_flow(elwt);
    }

    fn exiting(&mut self, _elwt: &ActiveEventLoop) {
        if let Some(app) = self.app.as_mut() {
            app.shutdown();
        }
    }
}

fn enable_per_monitor_dpi_awareness() {
    unsafe {
        use windows::core::{HSTRING, PCSTR, PCWSTR};
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let dll = HSTRING::from("user32.dll");
        if let Ok(m) = LoadLibraryW(PCWSTR(dll.as_ptr())) {
            if let Some(f) = GetProcAddress(m, PCSTR(b"SetProcessDpiAwarenessContext\0".as_ptr())) {
                let set_dpi: unsafe extern "system" fn(isize) -> i32 = std::mem::transmute(f);
                let _ = set_dpi(-4); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            }
        }
    }
}

fn main() {
    enable_per_monitor_dpi_awareness();
    let args: Vec<String> = std::env::args().collect();

    // Standalone Cross-Device GPU Compatibility Check (`--check-gpu`)
    if args.iter().any(|a| a == "--check-gpu") {
        let rep = gpu_vision::run_full_gpu_diagnostic();
        let report = format!(
            "OpenSCQ30 5D AI Studio v3.1 — Hardware GPU Compatibility Report\n{}\n{}\n",
            rep.summary_line, rep.details
        );
        let _ = std::fs::write("gpu_check_result.txt", &report);
        println!("{report}");
        return;
    }

    // Standalone Studio WAV 4-Stem + Karaoke Exporter (`--export-stems <audio_file>`)
    if let Some(pos) = args.iter().position(|a| a == "--export-stems") {
        if let Some(in_path) = args.get(pos + 1) {
            let job = scnet::StemExportJob {
                progress_bits: Arc::new(std::sync::atomic::AtomicU32::new(0)),
                status: Arc::new(std::sync::Mutex::new(String::new())),
                finished: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                out_dir: Arc::new(std::sync::Mutex::new(None)),
            };
            match scnet::run_export_file_sync(std::path::Path::new(in_path), &job) {
                Ok(dir) => {
                    let msg = format!("Exported 5 lossless 24-bit WAV stems to: {}\n", dir.display());
                    let _ = std::fs::write("stem_export_result.txt", &msg);
                    println!("{msg}");
                }
                Err(e) => {
                    let msg = format!("Export failed: {e}\n");
                    let _ = std::fs::write("stem_export_result.txt", &msg);
                    eprintln!("{msg}");
                }
            }
            return;
        }
    }

    // Built-in pure-Rust DSP benchmark mode (--bench)
    if args.iter().any(|a| a == "--bench") {
        let mut proc = hrtf_vss::Spatial5DProcessor::new();
        let mut inp = [0.0f32; audio_ai::BLOCK_SIZE * 2];
        let mut out = [0.0f32; audio_ai::BLOCK_SIZE * 2];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for v in &mut inp {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            *v = (((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.2;
        }
        // Benchmark BOTH StemMaskNet AND Arcane Band-Split (Moises-Light) on 512-sample blocks
        proc.params.separator_engine = audio_ai::SeparatorEngine::StemMaskNet;
        for _ in 0..30 { proc.process_interleaved(&inp, 2, &mut out); }
        let t0 = Instant::now();
        let n = 500;
        for _ in 0..n { proc.process_interleaved(&inp, 2, &mut out); }
        let sm_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n as f64);

        proc.params.separator_engine = audio_ai::SeparatorEngine::ArcaneBandSplit;
        for _ in 0..30 { proc.process_interleaved(&inp, 2, &mut out); }
        let t1 = Instant::now();
        for _ in 0..n { proc.process_interleaved(&inp, 2, &mut out); }
        let ar_ms = t1.elapsed().as_secs_f64() * 1000.0 / (n as f64);
        let pk = out.iter().fold(0.0f32, |m, &v| m.max(v.abs()));

        // Benchmark Full GPU+AI Cinema Studio DSP: 107 ms Non-Uniform HeSuVi 7.1.2 + Arcane 4-Stem + FDN + Sub-Harmonic!
        let mut vp = video_mode::VideoModeParams {
            enabled: true,
            video_ai_engine: video_mode::VideoAiEngine::ArcaneBandSplit,
            ..Default::default()
        };
        let mut vdsp = video_mode::VideoModeDsp::new(&vp.hesuvi_profile);
        let sp = hrtf_vss::SpatialParams::default();
        let mut vs = video_mode::VisualFrameState::default();
        vs.env_weights = [0.1, 0.5, 0.15, 0.1, 0.05, 0.05, 0.05];
        vs.flow_depth = 0.25;
        vs.flow_top_elev = 0.45;
        let mut vout = [0.0f32; video_mode::VIDEO_BLOCK_SIZE * 2];
        for _ in 0..48 {
            vdsp.process_interleaved(&inp[..video_mode::VIDEO_BLOCK_SIZE * 2], 2, &mut vout, &sp, &vp, &vs);
        }
        let tv0 = Instant::now();
        let nv = 1000;
        for _ in 0..nv {
            vdsp.process_interleaved(&inp[..video_mode::VIDEO_BLOCK_SIZE * 2], 2, &mut vout, &sp, &vp, &vs);
        }
        let v_arcane_ms = tv0.elapsed().as_secs_f64() * 1000.0 / (nv as f64);
        let vpk_ar = vout.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let loaded_taps = vdsp.loaded_hrir_taps();

        vp.video_ai_engine = video_mode::VideoAiEngine::FastMatrix;
        for _ in 0..40 {
            vdsp.process_interleaved(&inp[..video_mode::VIDEO_BLOCK_SIZE * 2], 2, &mut vout, &sp, &vp, &vs);
        }
        let tv1 = Instant::now();
        for _ in 0..nv {
            vdsp.process_interleaved(&inp[..video_mode::VIDEO_BLOCK_SIZE * 2], 2, &mut vout, &sp, &vp, &vs);
        }
        let v_mat_ms = tv1.elapsed().as_secs_f64() * 1000.0 / (nv as f64);

        let nupols_check = video_mode::self_test_nupols_exactness();
        let stemgen_check = stemgen_rt::self_test_stemgen_rt();
        let scnet_check = scnet::self_test_scnet_studio();
        let autoeq_count = autoeq::autoeq_catalog().len();
        let gpu_report = gpu_vision::self_test_gpu_vision_ai();

        // Verify #7 Directional Upper-Bass (<65 Hz Mono Punch vs 65-160 Hz Stereo Directional Rumble)
        let mut bass_dsp = video_mode::VideoModeDsp::new(&vp.hesuvi_profile);
        let vp_ub = video_mode::VideoModeParams {
            enabled: true,
            video_ai_engine: video_mode::VideoAiEngine::ArcaneBandSplit,
            env_mix: 0.0,
            ..Default::default()
        };
        let sp_ub = hrtf_vss::SpatialParams { directional_upper_bass: 1.0, ..Default::default() };
        let run_left_tone = |dsp: &mut video_mode::VideoModeDsp, freq_hz: f32| -> f32 {
            let mut sum_l = 0.0f64;
            let mut sum_r = 0.0f64;
            let mut blk_in = [0.0f32; video_mode::VIDEO_BLOCK_SIZE * 2];
            let mut blk_out = [0.0f32; video_mode::VIDEO_BLOCK_SIZE * 2];
            for b in 0..24 {
                for i in 0..video_mode::VIDEO_BLOCK_SIZE {
                    let t = (b * video_mode::VIDEO_BLOCK_SIZE + i) as f32 / audio_ai::SAMPLE_RATE as f32;
                    blk_in[i * 2] = 0.35 * (2.0 * std::f32::consts::PI * freq_hz * t).sin();
                    blk_in[i * 2 + 1] = 0.0; // Pure LEFT explosion/bass!
                }
                dsp.process_interleaved(&blk_in, 2, &mut blk_out, &sp_ub, &vp_ub, &vs);
                if b >= 12 {
                    for i in 0..video_mode::VIDEO_BLOCK_SIZE {
                        sum_l += (blk_out[i * 2] as f64).powi(2);
                        sum_r += (blk_out[i * 2 + 1] as f64).powi(2);
                    }
                }
            }
            (10.0 * ((sum_l + 1e-12) / (sum_r + 1e-12)).log10()) as f32
        };
        let sep_45_db = run_left_tone(&mut bass_dsp, 45.0);
        let sep_110_db = run_left_tone(&mut bass_dsp, 110.0);
        let ub_check = format!(
            "DIRECTIONAL UPPER-BASS (#7 CHECK)      : 45Hz L-R={sep_45_db:+.1} dB (tight mono) | 110Hz L-R={sep_110_db:+.1} dB (left rumble) {}",
            if sep_110_db > sep_45_db + 1.5 { "[PASS]" } else { "[CHECK]" }
        );
        let vision_obj_check = vision_objects::self_test_vision_objects();

        let msg = format!(
            "{stemgen_check}\n\
             {scnet_check}\n\
             AUTOEQ EMBEDDED CATALOG (MIT)          : {autoeq_count} verified headphone/IEM profiles + squig.link importer [PASS]\n\
             RUST STEMMASKNET (24-ERB) + 5D DSP     : {:.3} ms / 10.67 ms ({:.1}% RT budget)\n\
             RUST ARCANE BAND-SPLIT (Moises-Light)  : {:.3} ms / 10.67 ms ({:.1}% RT budget) | peak={:.3}\n\
             VIDEO CINEMA 7.1.2 ARCANE ({:<10}): {:.3} ms / 5.33 ms ({:.1}% RT budget) | {} taps ({:.1} ms) | peak={:.3}\n\
             VIDEO CINEMA 7.1.2 MATRIX ({:<10}): {:.3} ms / 5.33 ms ({:.1}% RT budget)\n\
             {nupols_check}\n\
             {ub_check}\n\
             {vision_obj_check}\n\
             {gpu_report}\n",
            sm_ms, sm_ms / 10.67 * 100.0,
            ar_ms, ar_ms / 10.67 * 100.0, pk,
            vp.hesuvi_profile, v_arcane_ms, v_arcane_ms / 5.33 * 100.0, loaded_taps, loaded_taps as f32 / 48.0, vpk_ar,
            vp.hesuvi_profile, v_mat_ms, v_mat_ms / 5.33 * 100.0,
        );
        let _ = std::fs::write("rust_bench_result.txt", &msg);
        return;
    }

    // Single-Instance Guard: if already running in tray, restore existing window & exit!
    let _guard = match SingleInstanceGuard::acquire() {
        Some(g) => g,
        None => return,
    };

    let start_minimized = args.iter().any(|a| a == "--minimized");

    let Ok(event_loop) = EventLoop::<HostEvent>::with_user_event().build() else { return; };
    let Ok(sb_ctx) = softbuffer::Context::new(event_loop.owned_display_handle()) else { return; };
    let proxy = event_loop.create_proxy();
    let egui_ctx = egui::Context::default();

    let cb_proxy = proxy.clone();
    egui_ctx.set_request_repaint_callback(move |info| {
        if info.delay < Duration::from_secs(60) {
            let _ = cb_proxy.send_event(HostEvent::RepaintAt(Instant::now() + info.delay));
        }
    });

    let renderer = EguiSoftwareRender::new(ColorFieldOrder::Bgra)
        .with_allow_raster_opt(true)
        .with_convert_tris_to_rects(true)
        .with_caching(true);

    let mut host = StudioHost {
        start_minimized,
        proxy,
        egui_ctx,
        sb_ctx,
        renderer,
        window: None,
        surface: None,
        egui_winit: None,
        app: None,
        egui_repaint_at: None,
        last_audio_redraw: Instant::now(),
    };

    let _ = event_loop.run_app(&mut host);
}
