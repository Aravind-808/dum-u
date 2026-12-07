import ctypes
from datetime import datetime
import os
import re
import shutil
import subprocess
import threading
import urllib.parse
import urllib.request
import webbrowser
import winsound

# Set this to your preferred Markdown / Obsidian folder:
NOTES_DIR = os.path.expandvars(r"%USERPROFILE%\Documents\VoiceNotes")

user32 = ctypes.windll.user32
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

VK_MEDIA = {
    "mute": 0xAD,
    "vol_down": 0xAE,
    "vol_up": 0xAF,
    "next": 0xB0,
    "prev": 0xB1,
    "play_pause": 0xB3,
}

_TIMER_LOCK = threading.Lock()
_ACTIVE_TIMERS: list[threading.Timer] = []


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


def start_timer(val: int, unit: str) -> str:
    val = max(1, int(val))
    seconds = val * 60 if unit == "min" else val
    label = f"{val} {'minute' if unit == 'min' else 'second'}{'s' if val != 1 else ''}"

    def _on_done():
        with _TIMER_LOCK:
            if t in _ACTIVE_TIMERS:
                _ACTIVE_TIMERS.remove(t)
        for freq, dur in ((880, 180), (1046, 180), (1318, 320)):
            winsound.Beep(freq, dur)
        # Non-blocking on timer thread; MB_ICONINFORMATION | MB_SYSTEMMODAL
        user32.MessageBoxW(0, f"Timer finished: {label}", "Edge Voice Daemon", 0x40 | 0x40000)

    t = threading.Timer(seconds, _on_done)
    t.daemon = True
    with _TIMER_LOCK:
        _ACTIVE_TIMERS.append(t)
    t.start()
    return f"Started timer for {label}"


def cancel_timers() -> str:
    with _TIMER_LOCK:
        n = len(_ACTIVE_TIMERS)
        for t in _ACTIVE_TIMERS:
            t.cancel()
        _ACTIVE_TIMERS.clear()
    return f"Cancelled {n} timer(s)" if n else "No active timers"


def save_markdown_note(text: str) -> str:
    os.makedirs(NOTES_DIR, exist_ok=True)
    now = datetime.now()
    filepath = os.path.join(NOTES_DIR, f"{now.strftime('%Y-%m-%d')}.md")
    is_new = not os.path.exists(filepath)
    with open(filepath, "a", encoding="utf-8") as f:
        if is_new:
            f.write(f"# Voice Notes — {now.strftime('%Y-%m-%d')}\n\n")
        f.write(f"- **{now.strftime('%H:%M:%S')}** — {text}\n")
    return f"Saved note to {filepath}"


def execute_action(cmd: dict) -> str:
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

    if act == "cancel_timer":
        return cancel_timers()

    if act == "note":
        text = cmd.get("text", "").strip()
        return save_markdown_note(text) if text else "Empty note"

    return "Ignored (none)"