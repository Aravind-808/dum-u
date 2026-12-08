import ctypes
from ctypes import wintypes
from datetime import datetime
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import winsound

# Set this to your preferred Markdown / Obsidian folder:
NOTES_DIR = os.path.expandvars(r"%USERPROFILE%\Documents\VoiceNotes")

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

VK_MEDIA = {
    "mute": 0xAD,
    "vol_down": 0xAE,
    "vol_up": 0xAF,
    "next": 0xB0,
    "prev": 0xB1,
    "play_pause": 0xB3,
}

_TIMER_LOCK = threading.Lock()
_ACTIVE_TIMERS: list[dict] = []
_DISCOVERED_SHORTCUTS: dict[str, str] = {}


def _tap_vk(vk: int, repeats: int = 1) -> None:
    for _ in range(repeats):
        user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY, 0)
        user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)


def _chord(*vks: int) -> None:
    for vk in vks:
        user32.keybd_event(vk, 0, 0, 0)
    for vk in reversed(vks):
        user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


def _find_chrome() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return shutil.which("chrome")


CHROME_EXE = _find_chrome()

CORE_APPS = ["vscode", "spotify", "chrome", "terminal", "notepad", "calculator", "explorer"]

SITE_ALIASES = {
    "youtube": "https://www.youtube.com",
    "youtube.com": "https://www.youtube.com",
    "leetcode": "https://leetcode.com",
    "leetcode.com": "https://leetcode.com",
    "lead code": "https://leetcode.com",
    "datastructures": "https://leetcode.com",
    "data structures": "https://leetcode.com",
    "github": "https://github.com",
    "github.com": "https://github.com",
    "google": "https://www.google.com",
    "google.com": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "reddit": "https://www.reddit.com",
    "chatgpt": "https://chatgpt.com",
}

CLOSE_EXES = {
    "vscode": "Code.exe",
    "spotify": "Spotify.exe",
    "chrome": "chrome.exe",
    "terminal": "WindowsTerminal.exe",
    "notepad": "notepad.exe",
    "calculator": "CalculatorApp.exe",
}
_EXE_TO_FRIENDLY = {exe.lower(): name for name, exe in CLOSE_EXES.items()}

_SKIP_SHORTCUT_WORDS = ("uninstall", "readme", "manual", "help", "website", "documentation")


def discover_apps(max_discovered: int = 25) -> list[str]:
    """Discover clean Start Menu app names alongside CORE_APPS."""
    global _DISCOVERED_SHORTCUTS
    _DISCOVERED_SHORTCUTS = {}

    start_dirs = [
        os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
        os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs"),
    ]
    for root_dir in start_dirs:
        if not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fname in filenames:
                if not fname.lower().endswith(".lnk"):
                    continue
                stem = os.path.splitext(fname)[0].strip().lower()
                if any(bad in stem for bad in _SKIP_SHORTCUT_WORDS):
                    continue
                clean = re.sub(r"[^a-z0-9 ]+", " ", stem)
                clean = " ".join(clean.split())
                if not (2 <= len(clean) <= 24) or clean in CORE_APPS:
                    continue
                if clean not in _DISCOVERED_SHORTCUTS:
                    _DISCOVERED_SHORTCUTS[clean] = os.path.join(dirpath, fname)
                    if len(_DISCOVERED_SHORTCUTS) >= max_discovered:
                        return CORE_APPS + sorted(_DISCOVERED_SHORTCUTS.keys())
    return CORE_APPS + sorted(_DISCOVERED_SHORTCUTS.keys())


def get_running_apps() -> list[str]:
    """Return friendly names of closeable apps that currently have a visible window."""
    found: set[str] = set()
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return True
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return True
        try:
            buf = ctypes.create_unicode_buffer(260)
            size = wintypes.DWORD(260)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                exe_name = os.path.basename(buf.value).lower()
                friendly = _EXE_TO_FRIENDLY.get(exe_name)
                if friendly:
                    found.add(friendly)
        finally:
            kernel32.CloseHandle(handle)
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return sorted(found)


def open_in_chrome(url: str) -> None:
    if CHROME_EXE:
        subprocess.Popen([CHROME_EXE, url])
    else:
        webbrowser.open(url)


def launch_app(target: str) -> str:
    local_app = os.path.expandvars(r"%LOCALAPPDATA%")
    roaming_app = os.path.expandvars(r"%APPDATA%")

    if target == "chrome":
        if CHROME_EXE:
            subprocess.Popen([CHROME_EXE])
            return "Launched Chrome"
        return "Chrome not found"

    if target == "vscode":
        for p in [
            rf"{local_app}\Programs\Microsoft VS Code\Code.exe",
            r"C:\Program Files\Microsoft VS Code\Code.exe",
        ]:
            if os.path.exists(p):
                subprocess.Popen([p])
                return "Launched VS Code"
        code_bin = shutil.which("code")
        if code_bin:
            os.startfile(code_bin)
            return "Launched VS Code"
        return "VS Code not found"

    if target == "spotify":
        exe = rf"{roaming_app}\Spotify\Spotify.exe"
        if os.path.exists(exe):
            subprocess.Popen([exe])
        else:
            os.startfile("spotify:")
        return "Launched Spotify"

    if target == "terminal":
        wt = shutil.which("wt")
        subprocess.Popen([wt] if wt else ["cmd.exe"])
        return "Launched Terminal"

    simple_exes = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "explorer": "explorer.exe",
    }
    if target in simple_exes:
        subprocess.Popen([simple_exes[target]])
        return f"Launched {target}"

    shortcut = _DISCOVERED_SHORTCUTS.get(target)
    if shortcut and os.path.exists(shortcut):
        os.startfile(shortcut)
        return f"Launched {target}"

    return f"Unknown app target: {target}"


def close_app(target: str) -> str:
    exe = CLOSE_EXES.get(target)
    if not exe:
        return f"Not in safe close list: {target}"

    subprocess.run(
        ["taskkill", "/IM", exe],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=0x08000000,  # CREATE_NO_WINDOW
    )
    return f"Closed {target} ({exe})"


def set_system_volume(level: int) -> str:
    level = max(0, min(100, int(level)))
    try:
        from comtypes import CLSCTX_ALL, CoInitialize
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        try:
            CoInitialize()
        except Exception:
            pass
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))
        volume.SetMasterVolumeLevelScalar(level / 100.0, None)
        return f"Volume set to {level}%"
    except Exception:
        # Zero-dependency fallback: Windows adjusts 2% per media key tap
        _tap_vk(VK_MEDIA["vol_down"], repeats=50)
        if level > 0:
            _tap_vk(VK_MEDIA["vol_up"], repeats=round(level / 2))
        return f"Volume ~{level}% (key fallback)"


def youtube_search_url(query: str) -> str:
    return "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)


def youtube_autoplay_url(query: str) -> str:
    search_url = youtube_search_url(query)
    try:
        req = urllib.request.Request(search_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
        if m:
            return f"https://www.youtube.com/watch?v={m.group(1)}"
    except Exception:
        pass
    return search_url


def _format_duration(seconds: int) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        mins = seconds // 60
        return f"{mins} minute{'s' if mins != 1 else ''}"
    if seconds >= 60:
        mins, rem = divmod(seconds, 60)
        return f"{mins}m {rem}s"
    return f"{seconds} second{'s' if seconds != 1 else ''}"


def _spawn_timer(seconds: int, label: str) -> None:
    entry: dict = {}

    def _on_done():
        with _TIMER_LOCK:
            if entry in _ACTIVE_TIMERS:
                _ACTIVE_TIMERS.remove(entry)
        for freq, dur in ((880, 180), (1046, 180), (1318, 320)):
            winsound.Beep(freq, dur)
        user32.MessageBoxW(0, f"Timer finished: {label}", "Edge Voice Daemon", 0x40 | 0x40000)

    t = threading.Timer(seconds, _on_done)
    t.daemon = True
    entry.update(
        {
            "timer": t,
            "end_time": time.time() + seconds,
            "seconds": seconds,
            "label": label,
        }
    )
    with _TIMER_LOCK:
        _ACTIVE_TIMERS.append(entry)
    t.start()


def start_timer(val: int, unit: str) -> str:
    val = max(1, int(val))
    seconds = val * 60 if unit == "min" else val
    label = _format_duration(seconds)
    _spawn_timer(seconds, label)
    return f"Started timer for {label}"


def extend_timer(val: int, unit: str) -> str:
    val = max(1, int(val))
    add_seconds = val * 60 if unit == "min" else val
    with _TIMER_LOCK:
        if not _ACTIVE_TIMERS:
            return "No active timer to extend"
        entry = _ACTIVE_TIMERS.pop()
        entry["timer"].cancel()
        remaining = max(1, int(round(entry["end_time"] - time.time())))
    new_seconds = remaining + add_seconds
    new_label = _format_duration(new_seconds)
    _spawn_timer(new_seconds, new_label)
    return f"Extended timer by {_format_duration(add_seconds)} (now {new_label} left)"


def cancel_timers() -> str:
    with _TIMER_LOCK:
        n = len(_ACTIVE_TIMERS)
        for entry in _ACTIVE_TIMERS:
            entry["timer"].cancel()
        _ACTIVE_TIMERS.clear()
    return f"Cancelled {n} timer(s)" if n else "No active timers"


def get_active_timers_summary() -> list[str]:
    now = time.time()
    with _TIMER_LOCK:
        return [
            f"{entry['label']} ({_format_duration(max(1, int(round(entry['end_time'] - now))))} left)"
            for entry in _ACTIVE_TIMERS
        ]


def save_markdown_note(text: str, tag: str = "note") -> str:
    os.makedirs(NOTES_DIR, exist_ok=True)
    now = datetime.now()
    filepath = os.path.join(NOTES_DIR, f"{now.strftime('%Y-%m-%d')}.md")
    is_new = not os.path.exists(filepath)
    ts = now.strftime("%H:%M:%S")
    if tag == "todo":
        line = f"- [ ] **{ts}** — {text}\n"
    elif tag in {"idea", "reminder"}:
        line = f"- **{ts}** `[{tag}]` — {text}\n"
    else:
        line = f"- **{ts}** — {text}\n"

    with open(filepath, "a", encoding="utf-8") as f:
        if is_new:
            f.write(f"# Voice Notes — {now.strftime('%Y-%m-%d')}\n\n")
        f.write(line)
    return f"Saved {tag} to {filepath}"


def save_bullet_note(items: list[str], tag: str = "note") -> str:
    clean_items = [x.strip() for x in items if x and x.strip()]
    if not clean_items:
        return "Empty bullet note"
    os.makedirs(NOTES_DIR, exist_ok=True)
    now = datetime.now()
    filepath = os.path.join(NOTES_DIR, f"{now.strftime('%Y-%m-%d')}.md")
    is_new = not os.path.exists(filepath)
    ts = now.strftime("%H:%M:%S")
    bullet_prefix = "  - [ ] " if tag == "todo" else "  - "

    with open(filepath, "a", encoding="utf-8") as f:
        if is_new:
            f.write(f"# Voice Notes — {now.strftime('%Y-%m-%d')}\n\n")
        f.write(f"- **{ts}** `[{tag}]`\n")
        for item in clean_items:
            f.write(f"{bullet_prefix}{item}\n")
    return f"Saved {len(clean_items)} bullet(s) to {filepath}"


def _execute_single(cmd: dict) -> str:
    act = cmd.get("action", "none")

    if act == "open_app":
        return launch_app(cmd.get("target", ""))

    if act == "close_app":
        return close_app(cmd.get("target", ""))

    if act == "open_site":
        raw = cmd.get("site", "").strip().lower()
        url = SITE_ALIASES.get(raw)
        if not url:
            if raw.startswith("http://") or raw.startswith("https://"):
                url = raw
            elif "." in raw and " " not in raw:
                url = f"https://{raw}"
            else:
                url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(raw)
        open_in_chrome(url)
        return f"Opened site: {url}"

    if act == "web_search":
        q = cmd.get("query", "").strip()
        if not q:
            return "Empty query"
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)
        open_in_chrome(url)
        return f"Google search: {q}"

    if act == "youtube_search":
        q = cmd.get("query", "").strip()
        if not q:
            return "Empty YouTube search"
        url = youtube_search_url(q)
        open_in_chrome(url)
        return f"YouTube search: {q}"

    if act == "youtube_play":
        q = cmd.get("query", "").strip()
        if not q:
            return "Empty YouTube query"
        url = youtube_autoplay_url(q)
        open_in_chrome(url)
        return f"YouTube play: {url}"

    if act == "media_ctrl":
        mcmd = cmd.get("cmd", "")
        vk = VK_MEDIA.get(mcmd)
        if not vk:
            return f"Unknown media command: {mcmd}"
        repeats = 5 if mcmd in {"vol_up", "vol_down"} else 1
        _tap_vk(vk, repeats=repeats)
        return f"Media: {mcmd}"

    if act == "set_volume":
        return set_system_volume(cmd.get("level", 50))

    if act == "sys_ctrl":
        scmd = cmd.get("cmd", "")
        if scmd == "lock":
            user32.LockWorkStation()
            return "Locked workstation"
        if scmd == "minimize_all":
            _chord(0x5B, 0x4D)
            return "Minimized all windows"
        if scmd == "screenshot":
            _chord(0x5B, 0x2C)
            return "Saved screenshot"
        return f"Unknown system command: {scmd}"

    if act == "timer":
        return start_timer(cmd.get("val", 25), cmd.get("unit", "min"))

    if act == "extend_timer":
        return extend_timer(cmd.get("val", 5), cmd.get("unit", "min"))

    if act == "cancel_timer":
        return cancel_timers()

    if act == "note":
        text = cmd.get("text", "").strip()
        tag = cmd.get("tag", "note")
        return save_markdown_note(text, tag=tag) if text else "Empty note"

    if act == "note_bullets":
        items = cmd.get("items", [])
        tag = cmd.get("tag", "note")
        return save_bullet_note(items, tag=tag)

    if act == "dictation":
        return f"Dictation: {cmd.get('cmd', 'start')}"

    return "Ignored (none)"


def _allow_lock(transcript: str) -> bool:
    low = transcript.lower()
    if not low:
        return True
    return "lock" in low or "done for the day" in low


def execute_action(cmd: dict, transcript: str = "") -> str:
    if "actions" in cmd and isinstance(cmd["actions"], list):
        results = []
        for sub in cmd["actions"]:
            if sub.get("action") == "sys_ctrl" and sub.get("cmd") == "lock":
                if not _allow_lock(transcript):
                    results.append("Blocked accidental lock")
                    continue
            results.append(_execute_single(sub))
        return " | ".join(results) if results else "Ignored (empty)"

    if cmd.get("action") == "sys_ctrl" and cmd.get("cmd") == "lock":
        if not _allow_lock(transcript):
            return "Blocked accidental lock"
    return _execute_single(cmd)