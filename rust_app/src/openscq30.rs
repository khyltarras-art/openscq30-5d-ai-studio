//! Native Rust OpenSCQ30 CLI Bridge (Soundcore R50i NC / A3959 & 40+ Soundcore models).
//! Embeds openscq30-cli.exe and extracts it once on first run to
//! %LOCALAPPDATA%\OpenSCQ30_5D_AI\bin\openscq30-cli.exe (or uses adjacent bin\openscq30-cli.exe).

use serde::Deserialize;
use std::collections::HashMap;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const EMBEDDED_CLI: &[u8] = include_bytes!("../../bin/openscq30-cli.exe");

pub const R50I_SPATIAL_EQ_CURVES: [(&str, [i32; 8]); 6] = [
    ("5D HRTF Flat Reference (Best for PC 5D)", [-30, -15, 0, 0, 10, 15, 10, 5]),
    ("R50i NC Deep Cinema", [25, 10, -5, 5, 15, 25, 20, 15]),
    ("FPS Footstep Precision", [-35, -20, -5, 10, 25, 35, 25, 10]),
    ("Audiophile Balanced Harman", [-15, -5, 5, 5, 10, 15, 10, 10]),
    ("BassUp V-Shape", [40, 25, -5, -10, 10, 25, 35, 35]),
    ("Flat (0 dB Hardware)", [0, 0, 0, 0, 0, 0, 0, 0]),
];

pub const OFFICIAL_EQ_PRESETS: [&str; 22] = [
    "SoundcoreSignature", "Acoustic", "BassBooster", "BassReducer", "Classical",
    "Podcast", "Dance", "Deep", "Electronic", "Flat", "HipHop", "Jazz", "Latin",
    "Lounge", "Piano", "Pop", "RnB", "Rock", "SmallSpeakers", "SpokenWord",
    "TrebleBooster", "TrebleReducer",
];

pub const BUTTON_ACTIONS: [&str; 8] = [
    "Disabled", "VolumeUp", "VolumeDown", "PreviousSong", "NextSong",
    "AmbientSoundMode", "VoiceAssistant", "PlayPause",
];

pub const BUTTON_GESTURES: [(&str, &str); 8] = [
    ("leftSinglePress", "Left Single Tap"),
    ("rightSinglePress", "Right Single Tap"),
    ("leftDoublePress", "Left Double Tap"),
    ("rightDoublePress", "Right Double Tap"),
    ("leftTriplePress", "Left Triple Tap"),
    ("rightTriplePress", "Right Triple Tap"),
    ("leftLongPress", "Left Long Press"),
    ("rightLongPress", "Right Long Press"),
];

#[derive(Clone, Debug, Deserialize)]
pub struct PairedDevice {
    #[serde(rename = "macAddress")]
    pub mac_address: String,
    pub model: String,
    #[serde(rename = "isDemo", default)]
    pub is_demo: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DeviceSnapshot {
    pub connected: bool,
    pub mac_address: String,
    pub model: String,
    pub is_demo: bool,
    pub values: HashMap<String, serde_json::Value>,
    pub error: String,
}

impl DeviceSnapshot {
    pub fn get_str(&self, key: &str) -> Option<String> {
        self.values.get(key).and_then(|v| match v {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
    }

    pub fn get_bool(&self, key: &str) -> bool {
        self.values.get(key).and_then(|v| v.as_bool()).unwrap_or(false)
    }

    pub fn get_i32(&self, key: &str, default: i32) -> i32 {
        self.values.get(key).and_then(|v| v.as_i64()).map(|v| v as i32).unwrap_or(default)
    }

    pub fn get_eq_db(&self) -> Option<[f32; 8]> {
        let arr = self.values.get("volumeAdjustments")?.as_array()?;
        if arr.len() != 8 { return None; }
        let mut out = [0.0f32; 8];
        for (i, v) in arr.iter().enumerate() {
            out[i] = (v.as_f64().unwrap_or(0.0) / 10.0) as f32;
        }
        Some(out)
    }

    pub fn parse_battery(&self, side: &str, chg_key: &str) -> (String, Option<i32>, bool) {
        let raw = self.get_str(&format!("batteryLevel{side}")).unwrap_or_else(|| "--".into());
        let mut pct = None;
        let mut txt = raw.clone();
        if let Some((num_s, den_s)) = raw.split_once('/') {
            if let (Ok(n), Ok(d)) = (num_s.trim().parse::<f32>(), den_s.trim().parse::<f32>()) {
                if d > 0.0 {
                    let p = ((100.0 * n / d).round() as i32).clamp(0, 100);
                    pct = Some(p);
                    txt = format!("{p}%");
                }
            }
        }
        let chg_s = self.get_str(chg_key).unwrap_or_default().to_lowercase();
        let chg = chg_s == "true" || chg_s == "yes" || chg_s == "charging";
        (format!("{} {}{}", &side[..1], txt, if chg { "⚡" } else { "" }), pct, chg)
    }
}

#[derive(Clone, Debug)]
pub struct ScannedBtDevice {
    pub name: String,
    pub mac: String,
    pub status: String,
    pub suggested_model: String,
}

pub fn resolve_openscq30_cli() -> Result<PathBuf, String> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["bin\\openscq30-cli.exe", "..\\bin\\openscq30-cli.exe", "..\\..\\bin\\openscq30-cli.exe"] {
                let p = dir.join(rel);
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
    }
    // Extract embedded binary ONCE into %LOCALAPPDATA%\OpenSCQ30_5D_AI\bin\openscq30-cli.exe atomically
    let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".into());
    let dir = PathBuf::from(base).join("OpenSCQ30_5D_AI").join("bin");
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let target = dir.join("openscq30-cli.exe");
    let need_write = match std::fs::metadata(&target) {
        Ok(m) => m.len() != EMBEDDED_CLI.len() as u64,
        Err(_) => true,
    };
    if need_write {
        let tmp = dir.join("openscq30-cli.exe.tmp");
        std::fs::write(&tmp, EMBEDDED_CLI).map_err(|e| format!("extract cli failed: {e}"))?;
        if std::fs::rename(&tmp, &target).is_err() {
            let _ = std::fs::remove_file(&target);
            if let Err(e) = std::fs::rename(&tmp, &target) {
                let _ = std::fs::remove_file(&tmp);
                if !target.is_file() {
                    return Err(format!("finalize cli extract failed: {e}"));
                }
            }
        }
    }
    Ok(target)
}

pub struct OpenScq30Bridge {
    cli_path: PathBuf,
}

impl OpenScq30Bridge {
    pub fn new() -> Result<Self, String> {
        Ok(Self { cli_path: resolve_openscq30_cli()? })
    }

    fn run(&self, args: &[&str]) -> (bool, String, String) {
        match Command::new(&self.cli_path)
            .args(args)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            Ok(out) => (
                out.status.success(),
                String::from_utf8_lossy(&out.stdout).trim().to_string(),
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ),
            Err(e) => (false, String::new(), e.to_string()),
        }
    }

    pub fn list_paired_devices(&self) -> Vec<PairedDevice> {
        let (ok, out, _) = self.run(&["paired-devices", "list", "--json"]);
        if !ok || out.is_empty() { return Vec::new(); }
        serde_json::from_str(&out).unwrap_or_default()
    }

    pub fn add_paired_device(&self, mac: &str, model: &str, demo: bool) -> Result<(), String> {
        let mut args = vec!["paired-devices", "add", "-a", mac, "-m", model];
        if demo { args.push("--demo"); }
        let (ok, out, err) = self.run(&args);
        if ok { Ok(()) } else { Err(if !err.is_empty() { err } else { out }) }
    }

    pub fn fetch_full_snapshot(&self, dev: &PairedDevice) -> DeviceSnapshot {
        let mut snap = DeviceSnapshot {
            mac_address: dev.mac_address.clone(),
            model: dev.model.clone(),
            is_demo: dev.is_demo,
            ..Default::default()
        };
        let (ok, out, err) = self.run(&["device", "-a", &dev.mac_address, "list-settings", "--json"]);
        if !ok {
            snap.error = if !err.is_empty() { err } else { "Could not connect via Bluetooth RFCOMM".into() };
            return snap;
        }
        let cats: serde_json::Value = match serde_json::from_str(&out) {
            Ok(v) => v,
            Err(e) => { snap.error = format!("JSON parse error: {e}"); return snap; }
        };
        let mut get_ids: Vec<String> = Vec::new();
        if let Some(arr) = cats.as_array() {
            for cat in arr {
                if let Some(settings) = cat.get("settings").and_then(|s| s.as_array()) {
                    for s in settings {
                        let stype = s.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        let sid = s.get("settingId").and_then(|t| t.as_str()).unwrap_or("");
                        if !sid.is_empty() && stype != "action" && stype != "importString" {
                            get_ids.push(sid.to_string());
                        }
                    }
                }
            }
        }
        if !get_ids.is_empty() {
            let mut owned: Vec<String> = vec!["device".into(), "-a".into(), dev.mac_address.clone(), "setting".into()];
            for sid in &get_ids {
                owned.push("-g".into());
                owned.push(sid.clone());
            }
            owned.push("--json".into());
            let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            let (ok2, out2, err2) = self.run(&refs);
            if ok2 && !out2.is_empty() {
                if let Ok(serde_json::Value::Array(items)) = serde_json::from_str(&out2) {
                    for it in items {
                        if let Some(sid) = it.get("settingId").and_then(|s| s.as_str()) {
                            let val = it.get("value")
                                .and_then(|v| v.get("value").cloned().or_else(|| Some(v.clone())))
                                .unwrap_or(serde_json::Value::Null);
                            snap.values.insert(sid.to_string(), val);
                        }
                    }
                }
            } else {
                snap.error = err2;
            }
        }
        snap.connected = true;
        snap
    }

    pub fn set_settings(&self, mac: &str, updates: &[(String, String)]) -> Result<(), String> {
        let mut owned: Vec<String> = vec!["device".into(), "-a".into(), mac.to_string(), "setting".into()];
        for (k, v) in updates {
            owned.push("-s".into());
            owned.push(format!("{k}={v}"));
        }
        owned.push("--json".into());
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let (ok, _out, err) = self.run(&refs);
        if ok { Ok(()) } else { Err(err) }
    }

    pub fn scan_windows_bluetooth() -> Vec<ScannedBtDevice> {
        let ps = "Get-PnpDevice -Class Bluetooth | Where-Object { $_.FriendlyName -and $_.InstanceId -match 'DEV_([0-9A-Fa-f]{12})' } | \
                  ForEach-Object { $m = [regex]::Match($_.InstanceId, 'DEV_([0-9A-Fa-f]{12})').Groups[1].Value; \
                  [PSCustomObject]@{ Name=$_.FriendlyName; Status=$_.Status; Mac=$m } } | ConvertTo-Json -Compress";
        let out = match Command::new("powershell")
            .args(["-NoProfile", "-Command", ps])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            _ => return Vec::new(),
        };
        if out.is_empty() { return Vec::new(); }
        let val: serde_json::Value = match serde_json::from_str(&out) {
            Ok(v) => v,
            Err(_) => return Vec::new(),
        };
        let list = match val {
            serde_json::Value::Array(a) => a,
            obj => vec![obj],
        };
        let mut seen = std::collections::HashSet::new();
        let mut res = Vec::new();
        for item in list {
            let mac_raw = item.get("Mac").and_then(|v| v.as_str()).unwrap_or("").to_uppercase();
            if mac_raw.len() == 12 && seen.insert(mac_raw.clone()) {
                let mac = format!(
                    "{}:{}:{}:{}:{}:{}",
                    &mac_raw[0..2], &mac_raw[2..4], &mac_raw[4..6],
                    &mac_raw[6..8], &mac_raw[8..10], &mac_raw[10..12]
                );
                let name = item.get("Name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let status = item.get("Status").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let low = name.to_lowercase();
                let suggested = if low.contains("r50i") || low.contains("p30i") {
                    "SoundcoreA3959".into()
                } else if low.contains("liberty 4 nc") {
                    "SoundcoreA3947".into()
                } else if low.contains("liberty 4") {
                    "SoundcoreA3953".into()
                } else if low.contains("space q45") {
                    "SoundcoreA3040".into()
                } else if low.contains("space a40") {
                    "SoundcoreA3936".into()
                } else if low.contains("life q30") {
                    "SoundcoreA3028".into()
                } else if low.contains("life q35") {
                    "SoundcoreA3027".into()
                } else if low.contains("life p3") {
                    "SoundcoreA3939".into()
                } else {
                    String::new()
                };
                res.push(ScannedBtDevice { name, mac, status, suggested_model: suggested });
            }
        }
        res.sort_by_key(|d| {
            let l = d.name.to_lowercase();
            (if l.contains("soundcore") || l.contains("r50") { 0u8 } else { 1u8 }, l)
        });
        res
    }
}
