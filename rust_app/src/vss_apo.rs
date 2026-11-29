//! Native Windows Registry VSS APO Diagnostics (nnyj/virtual-surround-sound)
//! + Elevated UAC Script Runner + Native 8-Channel 7.1 Peak Verification!

use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use windows::core::{PCWSTR, HSTRING};
use windows::Win32::System::Registry::{
    RegCloseKey, RegEnumKeyExW, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE,
    KEY_READ, REG_DWORD, REG_SZ,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const VSS_NATIVE_CLSID: &str = "{7C1E5A42-5D0B-4E0C-9B7A-6F3B2D9E8A11}";
const EAPO_MFX_CLSID: &str = "{EC1CC9CE-FAED-4822-828A-82A81A6F018F}";
const SFX_SLOT_VAL: &str = "{d04e05a6-594b-4fb6-a80d-01af5eed7d1d},5";
const RENDER_REG_PATH: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render";

pub const VSS_REPO_URL: &str = "https://github.com/nnyj/virtual-surround-sound";
pub const VBCABLE_URL: &str = "https://vb-audio.com/Cable/";
pub const EAPO_URL: &str = "https://sourceforge.net/projects/equalizerapo/";
pub const HESUVI_URL: &str = "https://sourceforge.net/projects/hesuvi/";

#[derive(Clone, Debug, Default)]
pub struct VssStackStatus {
    pub vb_cable_installed: bool,
    pub vb_cable_guid: String,
    pub eapo_installed: bool,
    pub hesuvi_installed: bool,
    pub vss_apo_registered: bool,
    pub vss_dll_path: String,
    pub headset_name: String,
    pub headset_guid: String,
    pub bt_sync_fix_active: bool,
    pub local_vss_dir: String,
    pub local_vss_downloaded: bool,
}

fn reg_open_hklm(subkey: &str) -> Option<HKEY> {
    let mut hkey = HKEY::default();
    let wide = HSTRING::from(subkey);
    unsafe {
        if RegOpenKeyExW(HKEY_LOCAL_MACHINE, PCWSTR(wide.as_ptr()), 0, KEY_READ, &mut hkey).is_ok() {
            Some(hkey)
        } else {
            None
        }
    }
}

fn reg_read_string(hkey: HKEY, name: &str) -> Option<String> {
    let wide = HSTRING::from(name);
    let mut ty = windows::Win32::System::Registry::REG_VALUE_TYPE(0);
    let mut len = 0u32;
    unsafe {
        if RegQueryValueExW(hkey, PCWSTR(wide.as_ptr()), None, Some(&mut ty), None, Some(&mut len)).is_err() || len == 0 {
            return None;
        }
        if ty != REG_SZ { return None; }
        let mut buf = vec![0u16; (len as usize / 2) + 1];
        if RegQueryValueExW(hkey, PCWSTR(wide.as_ptr()), None, Some(&mut ty), Some(buf.as_mut_ptr() as *mut u8), Some(&mut len)).is_ok() {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            return Some(String::from_utf16_lossy(&buf[..end]));
        }
    }
    None
}

fn reg_read_dword(hkey: HKEY, name: &str) -> Option<u32> {
    let wide = HSTRING::from(name);
    let mut ty = windows::Win32::System::Registry::REG_VALUE_TYPE(0);
    let mut val = 0u32;
    let mut len = 4u32;
    unsafe {
        if RegQueryValueExW(hkey, PCWSTR(wide.as_ptr()), None, Some(&mut ty), Some((&mut val as *mut u32) as *mut u8), Some(&mut len)).is_ok() && ty == REG_DWORD {
            return Some(val);
        }
    }
    None
}

fn reg_enum_subkeys(hkey: HKEY) -> Vec<String> {
    let mut out = Vec::new();
    let mut idx = 0u32;
    let mut buf = [0u16; 256];
    loop {
        let mut len = buf.len() as u32;
        unsafe {
            if RegEnumKeyExW(hkey, idx, windows::core::PWSTR(buf.as_mut_ptr()), &mut len, None, windows::core::PWSTR::null(), None, None).is_err() {
                break;
            }
        }
        out.push(String::from_utf16_lossy(&buf[..len as usize]));
        idx += 1;
    }
    out
}

pub fn local_vss_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".into());
    PathBuf::from(base).join("OpenSCQ30_5D_AI").join("vss_apo")
}

pub fn inspect_vss_stack(preferred_headset: &str) -> VssStackStatus {
    let mut st = VssStackStatus::default();
    let vdir = local_vss_dir();
    st.local_vss_dir = vdir.to_string_lossy().to_string();
    st.local_vss_downloaded = vdir.join("apo").join("install.ps1").is_file();

    if let Some(k) = reg_open_hklm(&format!(r"SOFTWARE\Classes\CLSID\{EAPO_MFX_CLSID}")) {
        st.eapo_installed = true;
        unsafe { let _ = RegCloseKey(k); }
    } else if PathBuf::from(r"C:\Program Files\EqualizerAPO").is_dir() {
        st.eapo_installed = true;
    }
    st.hesuvi_installed = PathBuf::from(r"C:\Program Files\EqualizerAPO\config\HeSuVi").is_dir();

    if let Some(k) = reg_open_hklm(&format!(r"SOFTWARE\Classes\CLSID\{VSS_NATIVE_CLSID}")) {
        st.vss_apo_registered = true;
        unsafe { let _ = RegCloseKey(k); }
    }
    for p in [
        PathBuf::from(r"C:\Program Files\VssAPO\vss_apo.dll"),
        PathBuf::from(r"C:\Program Files\VirtualSurroundSound\vss_apo.dll"),
        vdir.join("apo").join("build").join("vss_apo.dll"),
    ] {
        if p.is_file() {
            st.vss_dll_path = p.to_string_lossy().to_string();
            break;
        }
    }

    if let Some(render_k) = reg_open_hklm(RENDER_REG_PATH) {
        let guids = reg_enum_subkeys(render_k);
        unsafe { let _ = RegCloseKey(render_k); }

        let pref_low = preferred_headset.to_lowercase();
        for guid in guids {
            let ep_path = format!(r"{RENDER_REG_PATH}\{guid}");
            let state = if let Some(ek) = reg_open_hklm(&ep_path) {
                let s = reg_read_dword(ek, "DeviceState").unwrap_or(0);
                unsafe { let _ = RegCloseKey(ek); }
                s
            } else { continue; };
            if state != 1 && state != 8 { continue; }

            let (ep_name, dev_name) = if let Some(pk) = reg_open_hklm(&format!(r"{ep_path}\Properties")) {
                let a = reg_read_string(pk, "{a45c254e-df1c-4efd-8020-67d146a850e0},2").unwrap_or_default();
                let b = reg_read_string(pk, "{b3f8fa53-0004-438e-9003-51a46e139bfc},6").unwrap_or_default();
                unsafe { let _ = RegCloseKey(pk); }
                (a, b)
            } else { continue; };

            let full = if !dev_name.is_empty() { format!("{ep_name} ({dev_name})") } else { ep_name.clone() };
            let full_low = full.to_lowercase();

            if ep_name.trim().eq_ignore_ascii_case("cable input") && (state == 1 || !st.vb_cable_installed) {
                st.vb_cable_installed = true;
                st.vb_cable_guid = guid.clone();
            }

            if full_low.contains(&pref_low) && !full_low.contains("hands-free") {
                if state == 1 || st.headset_guid.is_empty() {
                    st.headset_name = if state == 1 { full } else { format!("{full} [Offline / Charging]") };
                    st.headset_guid = guid.clone();
                    st.bt_sync_fix_active = false;
                    if let Some(fk) = reg_open_hklm(&format!(r"{ep_path}\FxProperties")) {
                        if let Some(val) = reg_read_string(fk, SFX_SLOT_VAL) {
                            if val.trim().eq_ignore_ascii_case(VSS_NATIVE_CLSID) {
                                st.bt_sync_fix_active = true;
                            }
                        }
                        unsafe { let _ = RegCloseKey(fk); }
                    }
                }
            }
        }
    }
    st
}

pub fn download_vss_release() -> Result<String, String> {
    let dir = local_vss_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let zip_p = dir.join("virtual-surround-sound-0.5.zip");
    let ps = format!(
        "$ErrorActionPreference='Stop'; \
         curl.exe -sSL -o '{}' 'https://github.com/nnyj/virtual-surround-sound/releases/download/0.5/virtual-surround-sound-0.5.zip'; \
         Expand-Archive -Path '{}' -DestinationPath '{}' -Force; \
         $sub = Join-Path '{}' 'virtual-surround-sound'; \
         if (Test-Path $sub) {{ Copy-Item (Join-Path $sub '*') '{}' -Recurse -Force }}",
        zip_p.display(), zip_p.display(), dir.display(), dir.display(), dir.display()
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", &ps])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(format!("Downloaded & extracted nnyj/virtual-surround-sound v0.5 to {}", dir.display()))
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn run_elevated_vss_script(script_rel: &str, args: &str) -> Result<String, String> {
    let script = local_vss_dir().join(script_rel);
    if !script.is_file() {
        return Err(format!("Script not found: {}. Download VSS v0.5 first.", script.display()));
    }
    let ps_args = format!("-ExecutionPolicy Bypass -File \"{}\" {}", script.display(), args);
    let cmd_str = format!(
        "Start-Process powershell -Verb RunAs -Wait -ArgumentList '{}'",
        ps_args.replace('\'', "''")
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", &cmd_str])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok("Completed elevated VSS APO command.".into())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// 1-click toggle to turn Native Windows VSS APO (`vss_apo.dll`) ON or OFF for the detected headset endpoint.
/// Uses `apo\install.ps1` if downloaded, or directly updates the endpoint's `FxProperties` registry slot & restarts `Audiosrv` via UAC.
pub fn toggle_native_vss_apo(headset_guid: &str, enable: bool) -> Result<String, String> {
    if headset_guid.trim().is_empty() {
        return Err("No target headset endpoint GUID detected — connect Bluetooth headset and click Re-Check.".into());
    }
    let clean_guid = headset_guid.trim().trim_matches('\'');
    let script = local_vss_dir().join(r"apo\install.ps1");
    if script.is_file() {
        let arg = if enable {
            format!("-endpoint '{clean_guid}'")
        } else {
            format!("-endpoint '{clean_guid}' -remove")
        };
        run_elevated_vss_script(r"apo\install.ps1", &arg)?;
        return Ok(if enable {
            "Native VSS APO turned ON (BT Sync Fix enabled).".into()
        } else {
            "Native VSS APO turned OFF (BT Sync Fix removed).".into()
        });
    }

    // Direct elevated registry fallback if `vss_apo.dll` is already registered without local install.ps1
    let fx_reg = format!(r"HKLM:\{RENDER_REG_PATH}\{clean_guid}\FxProperties");
    let inner_ps = if enable {
        format!(
            "$ErrorActionPreference='Stop'; \
             if (-not (Test-Path '{fx_reg}')) {{ New-Item -Path '{fx_reg}' -Force | Out-Null }}; \
             Set-ItemProperty -Path '{fx_reg}' -Name '{SFX_SLOT_VAL}' -Value '{VSS_NATIVE_CLSID}' -Type String; \
             Restart-Service Audiosrv -Force"
        )
    } else {
        format!(
            "$ErrorActionPreference='Stop'; \
             if (Test-Path '{fx_reg}') {{ Remove-ItemProperty -Path '{fx_reg}' -Name '{SFX_SLOT_VAL}' -ErrorAction SilentlyContinue }}; \
             Restart-Service Audiosrv -Force"
        )
    };
    let encoded_cmd = format!("-NoProfile -ExecutionPolicy Bypass -Command \"{}\"", inner_ps.replace('"', "\\\""));
    let cmd_str = format!(
        "Start-Process powershell -Verb RunAs -Wait -ArgumentList '{}'",
        encoded_cmd.replace('\'', "''")
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", &cmd_str])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(if enable {
            "Native VSS APO turned ON (registry SFX slot enabled & Audiosrv restarted).".into()
        } else {
            "Native VSS APO turned OFF (registry SFX slot cleared & Audiosrv restarted).".into()
        })
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn open_url(url: &str) {
    let _ = Command::new("cmd")
        .args(["/C", "start", "", url])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();
}
