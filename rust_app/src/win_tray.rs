//! Pure Win32 Desktop Integration (Zero extra tray/hotkey crates!):
//! - Local\ Single-Instance Mutex (re-launching restores running window!)
//! - Shell_NotifyIconW System Tray with dynamic status HICON + right-click popup menu
//!   + Windows Balloon Notifications (Low-Battery Toast!)
//! - Native Non-Focus-Stealing Tray-Corner Video Prompt Popup (Chrome YouTube / VLC!)
//! - Win32 RegisterHotKey global shortcuts:
//!     Ctrl+Alt+5 : Toggle 5D / VSS Master ON/OFF
//!     Ctrl+Alt+V : Toggle Zero-Lag Video Environmental Mode
//!     Ctrl+Alt+A : Cycle R50i NC ANC -> Transparency -> Normal
//!     Ctrl+Alt+G : Toggle R50i NC Gaming Mode
//!     Ctrl+Alt+L : Lock / Unlock AI Scene
//! - HKCU Windows Auto-Start (--minimized)

use crossbeam_channel::{unbounded, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::{PCWSTR, HSTRING};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, BOOL, COLORREF, ERROR_ALREADY_EXISTS, HANDLE, HWND, LPARAM,
    LRESULT, POINT, RECT, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, CreateBitmap, CreateFontW, CreatePen, CreateSolidBrush, DeleteObject, DrawTextW,
    EndPaint, FillRect, InvalidateRect, RoundRect, SelectObject, SetBkMode, SetTextColor,
    DT_CENTER, DT_END_ELLIPSIS, DT_LEFT, DT_SINGLELINE, DT_VCENTER, HBITMAP, PAINTSTRUCT, PS_SOLID,
    TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Memory::{SetProcessWorkingSetSizeEx, SETPROCESSWORKINGSETSIZEEX_FLAGS};
use windows::Win32::System::Registry::{
    RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW, HKEY,
    HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ,
};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentProcess};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, UnregisterHotKey, HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT,
};
use windows::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_WARNING, NIM_ADD, NIM_DELETE,
    NIM_MODIFY, NOTIFYICONDATAW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, EnumWindows, GetCursorPos, GetMessageW,
    GetWindowTextLengthW, GetWindowTextW, KillTimer, LoadCursorW, PostMessageW, RegisterClassW,
    SetForegroundWindow, SetTimer, SetWindowPos, ShowWindow, SystemParametersInfoW, TrackPopupMenu,
    TranslateMessage, HICON, HWND_TOPMOST, ICONINFO, IDC_ARROW, MF_SEPARATOR, MF_STRING, MSG,
    SPI_GETWORKAREA, SWP_NOACTIVATE, SW_HIDE, SW_RESTORE, SW_SHOWNOACTIVATE,
    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, TPM_BOTTOMALIGN, TPM_LEFTALIGN, WM_APP, WM_COMMAND,
    WM_HOTKEY, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT,
    WM_RBUTTONUP, WM_TIMER, WM_USER, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_POPUP,
};

const MUTEX_NAME: &str = "Local\\OpenSCQ30_5D_AI_Studio_Rust_SingleInstance";
const RUN_REG_PATH: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const RUN_VALUE_NAME: &str = "OpenSCQ30_5D_AI_Studio";

const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
const WM_TRAY_UPDATE: u32 = WM_USER + 10;
const WM_TRAY_NOTIFY: u32 = WM_USER + 11;
const WM_TRAY_QUIT: u32 = WM_USER + 12;
const WM_VIDEO_PROMPT_SHOW: u32 = WM_USER + 13;
const WM_VIDEO_PROMPT_HIDE: u32 = WM_USER + 14;

const ID_MENU_SHOW: usize = 1001;
const ID_MENU_TOGGLE_5D: usize = 1002;
const ID_MENU_TOGGLE_LIVE: usize = 1003;
const ID_MENU_CYCLE_ANC: usize = 1004;
const ID_MENU_TOGGLE_GAMING: usize = 1005;
const ID_MENU_QUIT: usize = 1006;
const ID_MENU_TOGGLE_VIDEO: usize = 1007;

const POPUP_W: i32 = 382;
const POPUP_H: i32 = 118;
const POPUP_TIMER_ID: usize = 99;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayState {
    Idle,
    Live5d,
    LiveAi,
    VideoSync,
    LowBatt,
}

#[derive(Clone, Debug)]
pub enum SystemEvent {
    ShowWindow,
    Toggle5d,
    ToggleLive,
    ToggleVideoMode,
    AcceptVideoPrompt,
    DismissVideoPrompt,
    CycleAnc,
    ToggleGaming,
    ToggleLockScene,
    QuitApp,
}

pub struct SingleInstanceGuard {
    handle: Option<HANDLE>,
}

impl SingleInstanceGuard {
    pub fn acquire() -> Option<Self> {
        let name = HSTRING::from(MUTEX_NAME);
        unsafe {
            let h = CreateMutexW(None, false, PCWSTR(name.as_ptr())).ok()?;
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(h);
                focus_existing_window();
                return None;
            }
            Some(Self { handle: Some(h) })
        }
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            unsafe { let _ = CloseHandle(h); }
        }
    }
}

pub fn focus_existing_window() {
    unsafe extern "system" fn enum_cb(hwnd: HWND, _lp: LPARAM) -> BOOL {
        let n = GetWindowTextLengthW(hwnd);
        if n > 0 {
            let mut buf = vec![0u16; (n + 1) as usize];
            GetWindowTextW(hwnd, &mut buf);
            let title = String::from_utf16_lossy(&buf[..n as usize]);
            if title.contains("OpenSCQ30 5D AI Studio") {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
                return BOOL(0);
            }
        }
        BOOL(1)
    }
    unsafe { let _ = EnumWindows(Some(enum_cb), LPARAM(0)); }
}

pub fn is_autostart_enabled() -> bool {
    let sub = HSTRING::from(RUN_REG_PATH);
    let val = HSTRING::from(RUN_VALUE_NAME);
    let mut hk = HKEY::default();
    unsafe {
        if RegOpenKeyExW(HKEY_CURRENT_USER, PCWSTR(sub.as_ptr()), 0, KEY_READ, &mut hk).is_ok() {
            let mut len = 0u32;
            let ok = RegQueryValueExW(hk, PCWSTR(val.as_ptr()), None, None, None, Some(&mut len)).is_ok() && len > 2;
            let _ = RegCloseKey(hk);
            return ok;
        }
    }
    false
}

pub fn set_autostart(enabled: bool) -> bool {
    let sub = HSTRING::from(RUN_REG_PATH);
    let val = HSTRING::from(RUN_VALUE_NAME);
    let mut hk = HKEY::default();
    unsafe {
        if RegOpenKeyExW(HKEY_CURRENT_USER, PCWSTR(sub.as_ptr()), 0, KEY_SET_VALUE, &mut hk).is_err() {
            return false;
        }
        let ok = if enabled {
            let exe = std::env::current_exe().unwrap_or_default();
            let cmd = format!("\"{}\" --minimized", exe.display());
            let mut w: Vec<u16> = cmd.encode_utf16().collect();
            w.push(0);
            let bytes = std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 2);
            RegSetValueExW(hk, PCWSTR(val.as_ptr()), 0, REG_SZ, Some(bytes)).is_ok()
        } else {
            let _ = RegDeleteValueW(hk, PCWSTR(val.as_ptr()));
            true
        };
        let _ = RegCloseKey(hk);
        ok
    }
}

/// Generate crisp 32x32 RGBA pixel buffer for both Window Icon and Dynamic Tray HICON!
pub fn generate_icon_rgba(size: u32, state: TrayState) -> Vec<u8> {
    let mut px = vec![0u8; (size * size * 4) as usize];
    let ring: [u8; 3] = match state {
        TrayState::LiveAi => [139, 92, 246],
        TrayState::Live5d => [0, 194, 255],
        TrayState::VideoSync => [16, 185, 129],
        TrayState::LowBatt => [245, 158, 11],
        TrayState::Idle => [100, 116, 139],
    };
    let s = size as f32;
    let c = s * 0.5;
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let dx = (fx - c) / c;
            let dy = (fy - c) / c;
            let r = (dx * dx + dy * dy).sqrt();
            let idx = ((y * size + x) * 4) as usize;

            // Rounded midnight badge background
            if dx.abs() < 0.94 && dy.abs() < 0.94 && r < 1.15 {
                let border = dx.abs() > 0.80 || dy.abs() > 0.80 || r > 1.03;
                if border {
                    px[idx] = ring[0]; px[idx + 1] = ring[1]; px[idx + 2] = ring[2]; px[idx + 3] = 255;
                } else {
                    px[idx] = 11; px[idx + 1] = 15; px[idx + 2] = 23; px[idx + 3] = 255;
                }

                // Headphone headband arc
                if r > 0.42 && r < 0.58 && dy < 0.12 {
                    px[idx] = 241; px[idx + 1] = 245; px[idx + 2] = 249; px[idx + 3] = 255;
                }
                // Earcups
                if dy > -0.05 && dy < 0.48 && ((dx > -0.64 && dx < -0.36) || (dx > 0.36 && dx < 0.64)) {
                    px[idx] = ring[0]; px[idx + 1] = ring[1]; px[idx + 2] = ring[2]; px[idx + 3] = 255;
                }
                // Center 5D core dot
                if ((dx * dx) + ((dy - 0.16) * (dy - 0.16))).sqrt() < 0.16 {
                    px[idx] = 139; px[idx + 1] = 92; px[idx + 2] = 246; px[idx + 3] = 255;
                }
                // Low-battery red alert dot in top-right corner
                if state == TrayState::LowBatt && ((dx - 0.55).powi(2) + (dy + 0.55).powi(2)).sqrt() < 0.24 {
                    px[idx] = 239; px[idx + 1] = 68; px[idx + 2] = 68; px[idx + 3] = 255;
                }
            }
        }
    }
    px
}

fn create_hicon_from_state(state: TrayState) -> HICON {
    let size = 32u32;
    let rgba = generate_icon_rgba(size, state);
    // Win32 CreateBitmap expects BGRA
    let mut bgra = Vec::with_capacity(rgba.len());
    for chunk in rgba.chunks_exact(4) {
        bgra.push(chunk[2]);
        bgra.push(chunk[1]);
        bgra.push(chunk[0]);
        bgra.push(chunk[3]);
    }
    let mask_bytes = vec![0u8; ((size * size) / 8) as usize];
    unsafe {
        let color_bmp: HBITMAP = CreateBitmap(size as i32, size as i32, 1, 32, Some(bgra.as_ptr() as *const _));
        let mask_bmp: HBITMAP = CreateBitmap(size as i32, size as i32, 1, 1, Some(mask_bytes.as_ptr() as *const _));
        let ii = ICONINFO {
            fIcon: BOOL(1),
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask_bmp,
            hbmColor: color_bmp,
        };
        let icon = CreateIconIndirect(&ii).unwrap_or_default();
        let _ = DeleteObject(color_bmp);
        let _ = DeleteObject(mask_bmp);
        icon
    }
}

pub fn trim_working_set() {
    unsafe {
        let _ = SetProcessWorkingSetSizeEx(
            GetCurrentProcess(),
            usize::MAX,
            usize::MAX,
            SETPROCESSWORKINGSETSIZEEX_FLAGS(0),
        );
    }
}

#[derive(Default)]
struct VideoPromptData {
    app_label: String,
    media_title: String,
    hover_btn: u8, // 0=none, 1=enable, 2=dismiss
}

struct TrayShared {
    tx: Sender<SystemEvent>,
    wake: Arc<dyn Fn() + Send + Sync>,
    pending_status: Mutex<Option<(TrayState, String)>>,
    pending_notify: Mutex<Option<(String, String)>>,
    video_prompt: Mutex<VideoPromptData>,
}

impl TrayShared {
    fn emit(&self, ev: SystemEvent) {
        let _ = self.tx.send(ev);
        (self.wake)();
    }
}

static TRAY_SHARED: OnceLock<TrayShared> = OnceLock::new();

pub struct TrayAndHotkeys {
    hwnd: usize,
    pub rx: Receiver<SystemEvent>,
    last_state: TrayState,
    last_tip: String,
}

impl TrayAndHotkeys {
    pub fn start(wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (tx, rx) = unbounded();
        let _ = TRAY_SHARED.set(TrayShared {
            tx,
            wake,
            pending_status: Mutex::new(None),
            pending_notify: Mutex::new(None),
            video_prompt: Mutex::new(VideoPromptData::default()),
        });

        let (hwnd_tx, hwnd_rx) = unbounded::<usize>();
        std::thread::Builder::new()
            .name("Win32TrayHotkeys".into())
            .spawn(move || run_tray_thread(hwnd_tx))
            .ok();

        let hwnd = hwnd_rx.recv().unwrap_or(0);
        Self { hwnd, rx, last_state: TrayState::Idle, last_tip: String::new() }
    }

    pub fn update_status(&mut self, state: TrayState, tip: &str) {
        if self.hwnd == 0 || (state == self.last_state && tip == self.last_tip) {
            return;
        }
        self.last_state = state;
        self.last_tip = tip.to_string();
        if let Some(sh) = TRAY_SHARED.get() {
            if let Ok(mut g) = sh.pending_status.lock() {
                *g = Some((state, tip.to_string()));
            }
            unsafe {
                let _ = PostMessageW(HWND(self.hwnd as *mut _), WM_TRAY_UPDATE, WPARAM(0), LPARAM(0));
            }
        }
    }

    pub fn notify(&self, title: &str, body: &str) {
        if self.hwnd == 0 { return; }
        if let Some(sh) = TRAY_SHARED.get() {
            if let Ok(mut g) = sh.pending_notify.lock() {
                *g = Some((title.to_string(), body.to_string()));
            }
            unsafe {
                let _ = PostMessageW(HWND(self.hwnd as *mut _), WM_TRAY_NOTIFY, WPARAM(0), LPARAM(0));
            }
        }
    }

    pub fn show_video_prompt(&self, app_label: &str, media_title: &str) {
        if self.hwnd == 0 { return; }
        if let Some(sh) = TRAY_SHARED.get() {
            if let Ok(mut g) = sh.video_prompt.lock() {
                g.app_label = app_label.to_string();
                g.media_title = media_title.to_string();
                g.hover_btn = 0;
            }
            unsafe {
                let _ = PostMessageW(HWND(self.hwnd as *mut _), WM_VIDEO_PROMPT_SHOW, WPARAM(0), LPARAM(0));
            }
        }
    }

    pub fn hide_video_prompt(&self) {
        if self.hwnd == 0 { return; }
        unsafe {
            let _ = PostMessageW(HWND(self.hwnd as *mut _), WM_VIDEO_PROMPT_HIDE, WPARAM(0), LPARAM(0));
        }
    }

    pub fn stop(&self) {
        if self.hwnd != 0 {
            unsafe {
                let _ = PostMessageW(HWND(self.hwnd as *mut _), WM_TRAY_QUIT, WPARAM(0), LPARAM(0));
            }
        }
    }
}

fn copy_wide(dst: &mut [u16], text: &str) {
    dst.fill(0);
    for (i, ch) in text.encode_utf16().take(dst.len().saturating_sub(1)).enumerate() {
        dst[i] = ch;
    }
}

fn run_tray_thread(hwnd_tx: Sender<usize>) {
    unsafe {
        let hinst = GetModuleHandleW(PCWSTR::null()).unwrap_or_default();
        let cls_name = HSTRING::from("OpenSCQ30_5D_TrayClass");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(tray_wnd_proc),
            hInstance: hinst.into(),
            lpszClassName: PCWSTR(cls_name.as_ptr()),
            ..Default::default()
        };
        RegisterClassW(&wc);

        let hwnd = CreateWindowExW(
            Default::default(),
            PCWSTR(cls_name.as_ptr()),
            PCWSTR(cls_name.as_ptr()),
            Default::default(),
            0, 0, 0, 0,
            HWND::default(),
            None,
            hinst,
            None,
        )
        .unwrap_or_default();

        let _ = hwnd_tx.send(hwnd.0 as usize);
        if hwnd.0.is_null() { return; }

        // Register sleek non-focus-stealing Tray-Corner Video Prompt popup window class
        let pop_cls = HSTRING::from("OpenSCQ30_5D_VideoPromptClass");
        let pop_wc = WNDCLASSW {
            lpfnWndProc: Some(video_prompt_wnd_proc),
            hInstance: hinst.into(),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: PCWSTR(pop_cls.as_ptr()),
            ..Default::default()
        };
        RegisterClassW(&pop_wc);

        let popup_hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            PCWSTR(pop_cls.as_ptr()),
            PCWSTR(pop_cls.as_ptr()),
            WS_POPUP,
            0, 0, POPUP_W, POPUP_H,
            HWND::default(),
            None,
            hinst,
            None,
        )
        .unwrap_or_default();

        // Register Global Win32 Hotkeys!
        let mods = HOT_KEY_MODIFIERS(MOD_CONTROL.0 | MOD_ALT.0 | MOD_NOREPEAT.0);
        let _ = RegisterHotKey(hwnd, 1, mods, b'5' as u32);
        let _ = RegisterHotKey(hwnd, 2, mods, b'A' as u32);
        let _ = RegisterHotKey(hwnd, 3, mods, b'G' as u32);
        let _ = RegisterHotKey(hwnd, 4, mods, b'L' as u32);
        let _ = RegisterHotKey(hwnd, 5, mods, b'V' as u32);

        // Add System Tray Icon
        let mut cur_icon = create_hicon_from_state(TrayState::Idle);
        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: 1,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: cur_icon,
            ..Default::default()
        };
        copy_wide(&mut nid.szTip, "OpenSCQ30 5D AI Studio — Soundcore R50i NC");
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
            match msg.message {
                WM_TRAY_UPDATE => {
                    if let Some(sh) = TRAY_SHARED.get() {
                        if let Some((st, tip)) = sh.pending_status.lock().ok().and_then(|mut g| g.take()) {
                            let new_icon = create_hicon_from_state(st);
                            nid.uFlags = NIF_ICON | NIF_TIP;
                            nid.hIcon = new_icon;
                            copy_wide(&mut nid.szTip, &tip);
                            let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                            let _ = DestroyIcon(cur_icon);
                            cur_icon = new_icon;
                        }
                    }
                }
                WM_TRAY_NOTIFY => {
                    if let Some(sh) = TRAY_SHARED.get() {
                        if let Some((title, body)) = sh.pending_notify.lock().ok().and_then(|mut g| g.take()) {
                            nid.uFlags = NIF_INFO;
                            nid.dwInfoFlags = NIIF_WARNING;
                            copy_wide(&mut nid.szInfoTitle, &title);
                            copy_wide(&mut nid.szInfo, &body);
                            let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                        }
                    }
                }
                WM_VIDEO_PROMPT_SHOW => {
                    if !popup_hwnd.0.is_null() {
                        let mut wa = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
                        let _ = SystemParametersInfoW(
                            SPI_GETWORKAREA,
                            0,
                            Some(&mut wa as *mut RECT as *mut std::ffi::c_void),
                            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
                        );
                        let x = wa.right - POPUP_W - 14;
                        let y = wa.bottom - POPUP_H - 14;
                        let _ = SetWindowPos(popup_hwnd, HWND_TOPMOST, x, y, POPUP_W, POPUP_H, SWP_NOACTIVATE);
                        let _ = ShowWindow(popup_hwnd, SW_SHOWNOACTIVATE);
                        let _ = InvalidateRect(popup_hwnd, None, true);
                        SetTimer(popup_hwnd, POPUP_TIMER_ID, 12_000, None);
                    }
                }
                WM_VIDEO_PROMPT_HIDE => {
                    if !popup_hwnd.0.is_null() {
                        let _ = KillTimer(popup_hwnd, POPUP_TIMER_ID);
                        let _ = ShowWindow(popup_hwnd, SW_HIDE);
                    }
                }
                WM_TRAY_QUIT => break,
                _ => {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }

        let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
        let _ = DestroyIcon(cur_icon);
        for id in 1..=5 { let _ = UnregisterHotKey(hwnd, id); }
        if !popup_hwnd.0.is_null() { let _ = DestroyWindow(popup_hwnd); }
        let _ = DestroyWindow(hwnd);
    }
}

#[inline]
fn rgb_cref(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

const BTN_ENABLE_RECT: RECT = RECT { left: 16, top: 76, right: 244, bottom: 106 };
const BTN_DISMISS_RECT: RECT = RECT { left: 254, top: 76, right: 366, bottom: 106 };

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x <= r.right && y >= r.top && y <= r.bottom
}

unsafe extern "system" fn video_prompt_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TIMER => {
            if wparam.0 == POPUP_TIMER_ID {
                let _ = KillTimer(hwnd, POPUP_TIMER_ID);
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let x = (lparam.0 & 0xFFFF) as i16 as i32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
            let hov = if pt_in_rect(BTN_ENABLE_RECT, x, y) { 1u8 }
                else if pt_in_rect(BTN_DISMISS_RECT, x, y) { 2u8 }
                else { 0u8 };
            if let Some(sh) = TRAY_SHARED.get() {
                if let Ok(mut g) = sh.video_prompt.lock() {
                    if g.hover_btn != hov {
                        g.hover_btn = hov;
                        let _ = InvalidateRect(hwnd, None, false);
                    }
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN | WM_LBUTTONUP => {
            if msg == WM_LBUTTONUP {
                let x = (lparam.0 & 0xFFFF) as i16 as i32;
                let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
                if pt_in_rect(BTN_ENABLE_RECT, x, y) {
                    let _ = KillTimer(hwnd, POPUP_TIMER_ID);
                    let _ = ShowWindow(hwnd, SW_HIDE);
                    if let Some(sh) = TRAY_SHARED.get() {
                        sh.emit(SystemEvent::AcceptVideoPrompt);
                    }
                } else if pt_in_rect(BTN_DISMISS_RECT, x, y) {
                    let _ = KillTimer(hwnd, POPUP_TIMER_ID);
                    let _ = ShowWindow(hwnd, SW_HIDE);
                    if let Some(sh) = TRAY_SHARED.get() {
                        sh.emit(SystemEvent::DismissVideoPrompt);
                    }
                }
            }
            LRESULT(0)
        }
        WM_PAINT => {
            let (app_lbl, media, hov) = TRAY_SHARED
                .get()
                .and_then(|sh| sh.video_prompt.lock().ok().map(|g| (g.app_label.clone(), g.media_title.clone(), g.hover_btn)))
                .unwrap_or_else(|| ("Video Player".into(), "Active Video".into(), 0));

            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let full = RECT { left: 0, top: 0, right: POPUP_W, bottom: POPUP_H };

            // Midnight Acoustic Studio card background & cyan glowing border
            let bg_br = CreateSolidBrush(rgb_cref(15, 23, 42));
            let border_pen = CreatePen(PS_SOLID, 2, rgb_cref(0, 194, 255));
            let old_br = SelectObject(hdc, bg_br);
            let old_pen = SelectObject(hdc, border_pen);
            let _ = FillRect(hdc, &full, bg_br);
            let _ = RoundRect(hdc, 1, 1, POPUP_W - 1, POPUP_H - 1, 12, 12);

            // Top accent strip
            let acc_br = CreateSolidBrush(rgb_cref(0, 194, 255));
            let acc_rc = RECT { left: 16, top: 10, right: 20, bottom: 30 };
            let _ = FillRect(hdc, &acc_rc, acc_br);
            let _ = DeleteObject(acc_br);

            SetBkMode(hdc, TRANSPARENT);
            let face = HSTRING::from("Segoe UI");
            let font_hdr = CreateFontW(15, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 5, 0, PCWSTR(face.as_ptr()));
            let font_sub = CreateFontW(14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, PCWSTR(face.as_ptr()));
            let font_btn = CreateFontW(14, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, PCWSTR(face.as_ptr()));

            // Header text
            let old_f = SelectObject(hdc, font_hdr);
            SetTextColor(hdc, rgb_cref(0, 194, 255));
            let mut hdr_w: Vec<u16> = format!("VIDEO DETECTED  •  {}", app_lbl.to_uppercase()).encode_utf16().collect();
            let mut r_hdr = RECT { left: 28, top: 9, right: POPUP_W - 14, bottom: 29 };
            DrawTextW(hdc, &mut hdr_w, &mut r_hdr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            // Media title
            SelectObject(hdc, font_sub);
            SetTextColor(hdc, rgb_cref(241, 245, 249));
            let mut tit_w: Vec<u16> = media.encode_utf16().collect();
            let mut r_tit = RECT { left: 16, top: 32, right: POPUP_W - 14, bottom: 52 };
            DrawTextW(hdc, &mut tit_w, &mut r_tit, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            // Subtitle
            SetTextColor(hdc, rgb_cref(148, 163, 184));
            let mut sub_w: Vec<u16> = "Enable zero-delay 5D environmental sound for this video?".encode_utf16().collect();
            let mut r_sub = RECT { left: 16, top: 52, right: POPUP_W - 14, bottom: 70 };
            DrawTextW(hdc, &mut sub_w, &mut r_sub, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            // Button 1: Enable Video Mode
            let b1_col = if hov == 1 { rgb_cref(56, 214, 255) } else { rgb_cref(0, 194, 255) };
            let b1_br = CreateSolidBrush(b1_col);
            let b1_pen = CreatePen(PS_SOLID, 1, b1_col);
            SelectObject(hdc, b1_br);
            SelectObject(hdc, b1_pen);
            let _ = RoundRect(hdc, BTN_ENABLE_RECT.left, BTN_ENABLE_RECT.top, BTN_ENABLE_RECT.right, BTN_ENABLE_RECT.bottom, 8, 8);
            SelectObject(hdc, font_btn);
            SetTextColor(hdc, rgb_cref(11, 15, 23));
            let mut b1_w: Vec<u16> = "Enable Video Mode (Zero-Lag)".encode_utf16().collect();
            let mut r_b1 = BTN_ENABLE_RECT;
            DrawTextW(hdc, &mut b1_w, &mut r_b1, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

            // Button 2: Not Now
            let b2_col = if hov == 2 { rgb_cref(51, 65, 85) } else { rgb_cref(30, 41, 59) };
            let b2_br = CreateSolidBrush(b2_col);
            let b2_pen = CreatePen(PS_SOLID, 1, rgb_cref(71, 85, 105));
            SelectObject(hdc, b2_br);
            SelectObject(hdc, b2_pen);
            let _ = RoundRect(hdc, BTN_DISMISS_RECT.left, BTN_DISMISS_RECT.top, BTN_DISMISS_RECT.right, BTN_DISMISS_RECT.bottom, 8, 8);
            SetTextColor(hdc, rgb_cref(203, 213, 225));
            let mut b2_w: Vec<u16> = "Not Now".encode_utf16().collect();
            let mut r_b2 = BTN_DISMISS_RECT;
            DrawTextW(hdc, &mut b2_w, &mut r_b2, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

            // Cleanup GDI handles cleanly
            SelectObject(hdc, old_f);
            SelectObject(hdc, old_br);
            SelectObject(hdc, old_pen);
            let _ = DeleteObject(font_hdr);
            let _ = DeleteObject(font_sub);
            let _ = DeleteObject(font_btn);
            let _ = DeleteObject(b1_br);
            let _ = DeleteObject(b1_pen);
            let _ = DeleteObject(b2_br);
            let _ = DeleteObject(b2_pen);
            let _ = DeleteObject(bg_br);
            let _ = DeleteObject(border_pen);
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe extern "system" fn tray_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_HOTKEY => {
            if let Some(sh) = TRAY_SHARED.get() {
                match wparam.0 {
                    1 => sh.emit(SystemEvent::Toggle5d),
                    2 => sh.emit(SystemEvent::CycleAnc),
                    3 => sh.emit(SystemEvent::ToggleGaming),
                    4 => sh.emit(SystemEvent::ToggleLockScene),
                    5 => sh.emit(SystemEvent::ToggleVideoMode),
                    _ => {}
                }
            }
            LRESULT(0)
        }
        WM_TRAY_CALLBACK => {
            let ev = lparam.0 as u32;
            if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                if let Some(sh) = TRAY_SHARED.get() {
                    sh.emit(SystemEvent::ShowWindow);
                }
            } else if ev == WM_RBUTTONUP {
                if let Ok(menu) = CreatePopupMenu() {
                    let add = |id: usize, txt: &str| {
                        let w = HSTRING::from(txt);
                        let _ = AppendMenuW(menu, MF_STRING, id, PCWSTR(w.as_ptr()));
                    };
                    add(ID_MENU_SHOW, "Open OpenSCQ30 5D AI Studio");
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                    add(ID_MENU_TOGGLE_VIDEO, "Toggle Video Sync Mode  (Ctrl+Alt+V)");
                    add(ID_MENU_TOGGLE_5D, "Toggle 5D / VSS ON-OFF  (Ctrl+Alt+5)");
                    add(ID_MENU_TOGGLE_LIVE, "Start / Stop Live Audio Engine");
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                    add(ID_MENU_CYCLE_ANC, "Cycle R50i NC ANC  (Ctrl+Alt+A)");
                    add(ID_MENU_TOGGLE_GAMING, "Toggle R50i NC Gaming Mode  (Ctrl+Alt+G)");
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                    add(ID_MENU_QUIT, "Quit (Restore Windows Audio)");

                    let mut pt = POINT::default();
                    let _ = GetCursorPos(&mut pt);
                    let _ = SetForegroundWindow(hwnd);
                    let _ = TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, None);
                    let _ = DestroyMenu(menu);
                }
            }
            LRESULT(0)
        }
        WM_COMMAND => {
            if let Some(sh) = TRAY_SHARED.get() {
                match wparam.0 & 0xFFFF {
                    ID_MENU_SHOW => sh.emit(SystemEvent::ShowWindow),
                    ID_MENU_TOGGLE_VIDEO => sh.emit(SystemEvent::ToggleVideoMode),
                    ID_MENU_TOGGLE_5D => sh.emit(SystemEvent::Toggle5d),
                    ID_MENU_TOGGLE_LIVE => sh.emit(SystemEvent::ToggleLive),
                    ID_MENU_CYCLE_ANC => sh.emit(SystemEvent::CycleAnc),
                    ID_MENU_TOGGLE_GAMING => sh.emit(SystemEvent::ToggleGaming),
                    ID_MENU_QUIT => sh.emit(SystemEvent::QuitApp),
                    _ => {}
                }
            }
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
