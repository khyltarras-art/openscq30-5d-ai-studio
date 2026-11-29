//! Lock-Free OpenTrack UDP (`:4242`) 6-DOF Head-Tracking Listener & 3D Speaker Stage Rotator.
//!
//! Compatible out-of-the-box with:
//! - **OpenTrack** (Windows webcam AITrack / NeuralNet / TrackIR / IMU)
//! - **SmoothTrack** (iPhone / Android FaceID over Wi-Fi)
//! - **HeadTracker / Arduino / BNO085** OpenTrack UDP protocol
//!
//! Protocol: 48-byte UDP packet = `[x, y, z, yaw, pitch, roll]` as 6 little-endian `f64`s
//! (yaw/pitch/roll in degrees). Runs on a tiny sleeping UDP thread (0.0% CPU when idle!) and
//! publishes smoothed head orientation atomically to BOTH audio threads (`hrtf_vss.rs` & `video_mode.rs`)
//! with ZERO mutex locks on the audio thread!

use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HeadTrackConfig {
    pub enabled: bool,
    pub port: u16,
    pub strength: f32,   // 0.0 .. 1.5 (1.0 = exact 1:1 head rotation!)
    pub invert_yaw: bool,
    pub smoothing: f32,  // 0.05 .. 0.85 (EMA responsiveness)
}

impl Default for HeadTrackConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: 4242,
            strength: 1.0,
            invert_yaw: false,
            smoothing: 0.35,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HeadPoseSnapshot {
    #[allow(dead_code)]
    pub active: bool,
    pub receiving: bool,
    pub yaw_deg: f32,   // + = turned right, - = turned left (recentered)
    pub pitch_deg: f32, // + = looking up, - = looking down (recentered)
    pub roll_deg: f32,
    pub packet_count: u64,
}

/// Lock-free shared head-tracking atomic state read directly by real-time audio DSP!
pub struct SharedHeadTrack {
    pub enabled: AtomicBool,
    pub receiving: AtomicBool,
    yaw_bits: AtomicU32,
    pitch_bits: AtomicU32,
    roll_bits: AtomicU32,
    raw_yaw_bits: AtomicU32,
    raw_pitch_bits: AtomicU32,
    raw_roll_bits: AtomicU32,
    zero_yaw_bits: AtomicU32,
    zero_pitch_bits: AtomicU32,
    zero_roll_bits: AtomicU32,
    strength_bits: AtomicU32,
    invert_yaw: AtomicBool,
    smoothing_bits: AtomicU32,
    packet_count: AtomicU64,
}

impl SharedHeadTrack {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            enabled: AtomicBool::new(false),
            receiving: AtomicBool::new(false),
            yaw_bits: AtomicU32::new(0.0f32.to_bits()),
            pitch_bits: AtomicU32::new(0.0f32.to_bits()),
            roll_bits: AtomicU32::new(0.0f32.to_bits()),
            raw_yaw_bits: AtomicU32::new(0.0f32.to_bits()),
            raw_pitch_bits: AtomicU32::new(0.0f32.to_bits()),
            raw_roll_bits: AtomicU32::new(0.0f32.to_bits()),
            zero_yaw_bits: AtomicU32::new(0.0f32.to_bits()),
            zero_pitch_bits: AtomicU32::new(0.0f32.to_bits()),
            zero_roll_bits: AtomicU32::new(0.0f32.to_bits()),
            strength_bits: AtomicU32::new(1.0f32.to_bits()),
            invert_yaw: AtomicBool::new(false),
            smoothing_bits: AtomicU32::new(0.35f32.to_bits()),
            packet_count: AtomicU64::new(0),
        })
    }

    pub fn apply_config(&self, cfg: &HeadTrackConfig) {
        self.enabled.store(cfg.enabled, Ordering::Relaxed);
        self.strength_bits.store(cfg.strength.clamp(0.0, 1.5).to_bits(), Ordering::Relaxed);
        self.invert_yaw.store(cfg.invert_yaw, Ordering::Relaxed);
        self.smoothing_bits.store(cfg.smoothing.clamp(0.05, 0.90).to_bits(), Ordering::Relaxed);
    }

    pub fn recenter(&self) {
        self.zero_yaw_bits.store(self.raw_yaw_bits.load(Ordering::Relaxed), Ordering::Relaxed);
        self.zero_pitch_bits.store(self.raw_pitch_bits.load(Ordering::Relaxed), Ordering::Relaxed);
        self.zero_roll_bits.store(self.raw_roll_bits.load(Ordering::Relaxed), Ordering::Relaxed);
        self.yaw_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        self.pitch_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        self.roll_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
    }

    /// Lock-free read on audio thread: returns `(yaw_deg, pitch_deg)` scaled by `strength` (0 when off/idle).
    #[inline]
    pub fn read_audio_angles(&self) -> (f32, f32) {
        if !self.enabled.load(Ordering::Relaxed) || !self.receiving.load(Ordering::Relaxed) {
            return (0.0, 0.0);
        }
        let s = f32::from_bits(self.strength_bits.load(Ordering::Relaxed));
        let mut yaw = f32::from_bits(self.yaw_bits.load(Ordering::Relaxed)) * s;
        if self.invert_yaw.load(Ordering::Relaxed) {
            yaw = -yaw;
        }
        let pitch = f32::from_bits(self.pitch_bits.load(Ordering::Relaxed)) * s;
        (yaw.clamp(-180.0, 180.0), pitch.clamp(-60.0, 60.0))
    }

    pub fn snapshot(&self) -> HeadPoseSnapshot {
        HeadPoseSnapshot {
            active: self.enabled.load(Ordering::Relaxed),
            receiving: self.receiving.load(Ordering::Relaxed),
            yaw_deg: f32::from_bits(self.yaw_bits.load(Ordering::Relaxed)),
            pitch_deg: f32::from_bits(self.pitch_bits.load(Ordering::Relaxed)),
            roll_deg: f32::from_bits(self.roll_bits.load(Ordering::Relaxed)),
            packet_count: self.packet_count.load(Ordering::Relaxed),
        }
    }
}

pub struct HeadTrackReceiver {
    pub shared: Arc<SharedHeadTrack>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    bound_port: u16,
    pub status: String,
}

impl HeadTrackReceiver {
    pub fn new(shared: Arc<SharedHeadTrack>) -> Self {
        Self {
            shared,
            stop: Arc::new(AtomicBool::new(false)),
            worker: None,
            bound_port: 0,
            status: "Idle (OpenTrack UDP :4242)".into(),
        }
    }

    pub fn sync(&mut self, cfg: &HeadTrackConfig) {
        self.shared.apply_config(cfg);
        if cfg.enabled {
            if self.worker.is_none() || self.bound_port != cfg.port {
                self.stop();
                self.start(cfg.port);
            }
        } else if self.worker.is_some() {
            self.stop();
        }
    }

    fn start(&mut self, port: u16) {
        self.stop.store(false, Ordering::SeqCst);
        let addr = format!("0.0.0.0:{port}");
        let sock = match UdpSocket::bind(&addr) {
            Ok(s) => s,
            Err(e) => {
                self.status = format!("UDP :{port} bind failed: {e}");
                return;
            }
        };
        let _ = sock.set_read_timeout(Some(Duration::from_millis(120)));
        let shared = self.shared.clone();
        let stop = self.stop.clone();
        self.bound_port = port;
        self.status = format!("Listening OpenTrack UDP :{port}");
        self.worker = std::thread::Builder::new()
            .name("OpenTrack-UDP".into())
            .spawn(move || {
                let mut buf = [0u8; 128];
                let mut yaw_ema = 0.0f32;
                let mut pitch_ema = 0.0f32;
                let mut roll_ema = 0.0f32;
                let mut last_pkt = Instant::now() - Duration::from_secs(10);

                while !stop.load(Ordering::Relaxed) {
                    match sock.recv(&mut buf) {
                        Ok(n) if n >= 48 => {
                            let raw_yaw = f64::from_le_bytes(buf[24..32].try_into().unwrap()) as f32;
                            let raw_pitch = f64::from_le_bytes(buf[32..40].try_into().unwrap()) as f32;
                            let raw_roll = f64::from_le_bytes(buf[40..48].try_into().unwrap()) as f32;
                            if raw_yaw.is_finite() && raw_pitch.is_finite() && raw_roll.is_finite() {
                                shared.raw_yaw_bits.store(raw_yaw.to_bits(), Ordering::Relaxed);
                                shared.raw_pitch_bits.store(raw_pitch.to_bits(), Ordering::Relaxed);
                                shared.raw_roll_bits.store(raw_roll.to_bits(), Ordering::Relaxed);

                                let zy = f32::from_bits(shared.zero_yaw_bits.load(Ordering::Relaxed));
                                let zp = f32::from_bits(shared.zero_pitch_bits.load(Ordering::Relaxed));
                                let zr = f32::from_bits(shared.zero_roll_bits.load(Ordering::Relaxed));

                                let dy = wrap_angle_deg(raw_yaw - zy);
                                let dp = wrap_angle_deg(raw_pitch - zp);
                                let dr = wrap_angle_deg(raw_roll - zr);

                                let alpha = f32::from_bits(shared.smoothing_bits.load(Ordering::Relaxed)).clamp(0.05, 0.90);
                                yaw_ema += wrap_angle_deg(dy - yaw_ema) * alpha;
                                pitch_ema += (dp - pitch_ema) * alpha;
                                roll_ema += (dr - roll_ema) * alpha;

                                shared.yaw_bits.store(yaw_ema.to_bits(), Ordering::Relaxed);
                                shared.pitch_bits.store(pitch_ema.to_bits(), Ordering::Relaxed);
                                shared.roll_bits.store(roll_ema.to_bits(), Ordering::Relaxed);
                                shared.receiving.store(true, Ordering::Relaxed);
                                shared.packet_count.fetch_add(1, Ordering::Relaxed);
                                last_pkt = Instant::now();
                            }
                        }
                        _ => {
                            if last_pkt.elapsed() > Duration::from_secs(2) {
                                shared.receiving.store(false, Ordering::Relaxed);
                            }
                        }
                    }
                }
                shared.receiving.store(false, Ordering::Relaxed);
            })
            .ok();
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.shared.receiving.store(false, Ordering::Relaxed);
        self.bound_port = 0;
        self.status = "Idle (OpenTrack UDP)".into();
    }
}

impl Drop for HeadTrackReceiver {
    fn drop(&mut self) {
        self.stop();
    }
}

#[inline]
fn wrap_angle_deg(mut deg: f32) -> f32 {
    while deg > 180.0 { deg -= 360.0; }
    while deg < -180.0 { deg += 360.0; }
    deg
}

/// Rotate the 7 horizontal virtual speakers (`[FL -30, FR +30, FC 0, SL -92, SR +92, BL -138, BR +138]`)
/// counter-clockwise by `-head_yaw_deg` using constant-power VBAP interpolation!
/// When the listener turns their head RIGHT (`+yaw`), the virtual world stays anchored in the room
/// by rotating the speaker feeds LEFT (`-yaw`) across the 7 fixed HRTF speaker convolvers!
/// Returns a 7×7 mixing matrix `M[dst_spk][src_spk]` (`row-major`, zero heap allocations!).
pub fn compute_7ch_yaw_rotation_matrix(head_yaw_deg: f32) -> [[f32; 7]; 7] {
    // Sorted ring order around the listener (clockwise from front 0°):
    // FC(2)=0°, FR(1)=+30°, SR(4)=+92°, BR(6)=+138°, BL(5)=+222°(-138°), SL(3)=+268°(-92°), FL(0)=+330°(-30°)
    const RING_SPK: [usize; 7] = [2, 1, 4, 6, 5, 3, 0];
    const RING_ANG: [f32; 7] = [0.0, 30.0, 92.0, 138.0, 222.0, 268.0, 330.0];

    let mut mat = [[0.0f32; 7]; 7];
    if head_yaw_deg.abs() < 0.25 {
        for i in 0..7 {
            mat[i][i] = 1.0;
        }
        return mat;
    }

    for (ri, &src_spk) in RING_SPK.iter().enumerate() {
        // Sound stays fixed in the room: turning head RIGHT (+yaw) shifts source azimuth LEFT (-yaw).
        let mut target = (RING_ANG[ri] - head_yaw_deg) % 360.0;
        if target < 0.0 { target += 360.0; }

        // Find enclosing speaker pair on the ring
        let mut seg = 6usize;
        for k in 0..6 {
            if target >= RING_ANG[k] && target < RING_ANG[k + 1] {
                seg = k;
                break;
            }
        }
        let next = (seg + 1) % 7;
        let a0 = RING_ANG[seg];
        let mut span = RING_ANG[next] - a0;
        if span <= 0.0 { span += 360.0; }
        let mut d = target - a0;
        if d < 0.0 { d += 360.0; }
        let t = (d / span).clamp(0.0, 1.0);
        // Constant-power sine/cosine panning law (zero volume dip between speakers!)
        let g0 = (t * std::f32::consts::FRAC_PI_2).cos();
        let g1 = (t * std::f32::consts::FRAC_PI_2).sin();
        mat[RING_SPK[seg]][src_spk] += g0;
        mat[RING_SPK[next]][src_spk] += g1;
    }
    mat
}
