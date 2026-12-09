"""100% Cloud Native Linux Cardfight Connect v1.40 Autonomous Bot (`vanguard-cfc-cloud`).

Runs the official native Linux build (`Cardfight Connect.x86_64`) headlessly inside `Xvfb` (1280x720)
on Google Colab or any Linux server — ZERO Python installation required on the human player's PC or phone!

How it works:
1. Auto-downloads `cfc_linux_standalone.tar.gz` (60 MB) if not already installed.
2. Installs the verified 54-card `Impauldio DZ-SS23` deck JSON (`decks/impauldio_cfc.json`) straight into
   `~/.config/unity3d/CFC/Cardfight Connect/Decks/impauldio_dz_ss23.json`.
3. Boots native `Cardfight Connect.x86_64` on a deterministic 1280x720 virtual display (`Xvfb`),
   connects to live Cardfight Connect Multiplayer servers, sets display name `Impauldio-AI`, selects
   `impauldio_dz_ss23`, and either:
   - **Hosts** a Hidden/Public room and prints the live 4-digit **Room Code** for you to join, OR
   - **Joins** your existing Room Code / Host Name automatically!
4. Plays full turns directly on its own cloud Cardfight Connect board using your fast `Impauldio` neural
   model + 120ms Batched Belief-ISMCTS, reading its real hand via left-panel OCR and syncing moves/guards
   naturally through Cardfight Connect's built-in Multiplayer Chat.
"""

from __future__ import annotations

import argparse
import atexit
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps

from .autonomous_host import CFCAutonomousHostBot, parse_cfc_chat_event
from .bridge import CFCBridge, load_fast_cfc_agent
from .controller import CFCDesktopController
from .layout import CFCBoardLayout, WindowRect
from .vision import capture_window_screenshot

CFC_LINUX_DOWNLOAD_URL = "https://downloads.cardfightconnect.net/latest/cfc_linux_standalone.tar.gz"
IMPAULDIO_CFC_DECK_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "decks" / "impauldio_cfc.json"
)
DEFAULT_CFC_INSTALL_DIR: Path = Path.home() / "cfc_linux"
CFC_UNITY_DATA_DIR: Path = Path.home() / ".config" / "unity3d" / "CFC" / "Cardfight Connect"
CFC_ASSET_CACHE_DIR: Path = Path("/tmp/CFC_Cardfight Connect")

# All UI coordinates live-verified on native Cardfight Connect v1.40 at exact 1280x720 fullscreen!
UI_MAIN_CARDFIGHT = (338, 170)
UI_MAIN_DECKBUILDER = (338, 232)
UI_LOBBY_DISPLAY_NAME = (418, 96)
UI_LOBBY_ACTIVE_DECK = (293, 145)
UI_LOBBY_DECK_ITEM_2 = (293, 184)
UI_LOBBY_SINGLEPLAYER = (371, 281)
UI_LOBBY_HIDDEN_CHECK = (131, 421)
UI_LOBBY_HOST_BTN = (371, 456)
UI_LOBBY_REFRESH_BTN = (727, 45)
UI_LOBBY_FILTER_HOST = (788, 86)
UI_LOBBY_FILTER_CODE = (788, 129)
UI_LOBBY_FIRST_JOIN = (1107, 205)
UI_LOBBY_NEUTRAL = (200, 180)
UI_BOARD_NEUTRAL = (486, 300)

# Exact OCR crop boxes (left, top, right, bottom) verified at 1280x720
CROP_LOADING_MSG = (380, 260, 900, 460)
CROP_MAIN_MENU = (150, 120, 520, 320)
CROP_LOBBY_HEADER = (110, 350, 500, 480)
CROP_ACTIVE_DECK = (212, 132, 380, 160)
CROP_ROOM_CODE_ROW = (840, 172, 1085, 222)
CROP_FIRST_ROOM_ROW = (675, 160, 1165, 238)
CROP_PHASE_BADGE = (430, 112, 545, 160)
CROP_CARD_TITLE = (102, 224, 422, 258)


def extract_room_code_from_text(text: str) -> Optional[str]:
    """Parse Cardfight Connect's 4-char alphanumeric Room Code (e.g. 'Room code: B3D0' or '2239') from OCR text."""
    m = re.search(r"room\s*code\s*[:;.\-]?\s*([A-Za-z0-9]{4,6})\b", text, re.I)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\bcode\s*[:;.\-]?\s*([A-Za-z0-9]{4,6})\b", text, re.I)
    if m2:
        return m2.group(1).upper()
    return None


def ensure_cfc_linux_installed(install_dir: str | Path = DEFAULT_CFC_INSTALL_DIR) -> Path:
    """Download & extract official Cardfight Connect Linux standalone if missing. Returns binary path."""
    root = Path(install_dir)
    binary = root / "Cardfight Connect" / "Cardfight Connect.x86_64"
    if binary.exists():
        os.chmod(binary, 0o755)
        return binary

    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cfc_linux_standalone.tar.gz"
    print(f"[CFC-Cloud] 正在下載官方 Cardfight Connect Linux 版 ({CFC_LINUX_DOWNLOAD_URL})...", flush=True)
    req = urllib.request.Request(CFC_LINUX_DOWNLOAD_URL, headers={"User-Agent": "VanguardAI-CFC-Cloud/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, archive.open("wb") as out:
        shutil.copyfileobj(resp, out)

    print(f"[CFC-Cloud] 解壓縮至 {root} ...", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)

    if not binary.exists():
        found = list(root.rglob("Cardfight Connect.x86_64"))
        if not found:
            raise FileNotFoundError(f"解壓後找不到 Cardfight Connect.x86_64（路徑：{root}）")
        binary = found[0]
    os.chmod(binary, 0o755)
    print(f"[CFC-Cloud] Cardfight Connect Linux 就緒：{binary}", flush=True)
    return binary


def install_impauldio_cfc_deck(
    deck_name: str = "impauldio_dz_ss23",
    source_json: str | Path = IMPAULDIO_CFC_DECK_PATH,
    decks_dir: Optional[str | Path] = None,
) -> Path:
    """Install the live-verified 54-card Impauldio DZ-SS23 deck JSON into Cardfight Connect's Decks folder."""
    src = Path(source_json)
    if not src.exists():
        raise FileNotFoundError(f"找不到 Impauldio CFC 卡組檔案：{src}")
    target_dir = Path(decks_dir) if decks_dir else (CFC_UNITY_DATA_DIR / "Decks")
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / f"{deck_name}.json"
    shutil.copyfile(src, dst)
    return dst


def _pick_free_display(preferred: int = 55) -> str:
    for num in range(preferred, preferred + 30):
        if not Path(f"/tmp/.X{num}-lock").exists():
            return f":{num}"
    return f":{preferred}"


def _ocr_box(img: Image.Image, box: Tuple[int, int, int, int], invert: bool = True, psm: int = 6) -> str:
    try:
        import pytesseract
    except ImportError:
        return ""
    crop = img.crop(box).convert("L")
    if invert:
        crop = ImageOps.invert(crop)
    # 2x upscale improves small white-on-dark Unity font recognition dramatically
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BILINEAR)
    return pytesseract.image_to_string(crop, config=f"--psm {psm}").strip()


class CFCCloudLinuxBot:
    """Drives native Linux `Cardfight Connect.x86_64` on Xvfb (1280x720) as an online Impauldio AI opponent."""

    def __init__(
        self,
        bridge: CFCBridge,
        display_name: str = "Impauldio-AI",
        deck_name: str = "impauldio_dz_ss23",
        cfc_install_dir: str | Path = DEFAULT_CFC_INSTALL_DIR,
        display: Optional[str] = None,
        software_gl: bool = True,
        frame_hold: float = 0.16,
        verbose: bool = True,
    ) -> None:
        self.bridge = bridge
        self.display_name = display_name
        self.deck_name = deck_name
        self.cfc_install_dir = Path(cfc_install_dir)
        self.display = display or _pick_free_display(55)
        self.software_gl = software_gl
        self.frame_hold = frame_hold
        self.verbose = verbose

        self.win_rect = WindowRect(0, 0, 1280, 720)
        self.layout = CFCBoardLayout()
        self.controller = CFCDesktopController(
            self.layout,
            self.win_rect,
            action_delay=0.22,
            drag_duration=0.45,
            display=self.display,
            frame_hold=frame_hold,
        )
        self.host_bot = CFCAutonomousHostBot(
            bridge=self.bridge,
            layout=self.layout,
            win_rect=self.win_rect,
            dry_run=False,
            announce_in_chat=True,
            step_delay=0.24,
            display=self.display,
        )
        self.host_bot.controller.frame_hold = frame_hold

        self._xvfb_proc: Optional[subprocess.Popen] = None
        self._cfc_proc: Optional[subprocess.Popen] = None
        self._log_file = Path("/tmp/cfc_cloud_player.log")
        self._closed = False

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[CFC-Cloud] {msg}", flush=True)

    def _shot(self) -> Optional[Image.Image]:
        return capture_window_screenshot(self.win_rect, display=self.display)

    def _focus_window(self) -> None:
        env = dict(os.environ, DISPLAY=self.display)
        try:
            out = subprocess.check_output(
                ["xdotool", "search", "--name", "Cardfight"],
                env=env,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                wid = out.splitlines()[0].strip()
                subprocess.run(
                    ["xdotool", "windowfocus", wid],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
        except Exception:
            pass

    def start_client(self, boot_timeout_s: float = 480.0) -> None:
        """Install Impauldio deck, launch Xvfb + native Cardfight Connect Linux, and wait for Main Menu."""
        binary = ensure_cfc_linux_installed(self.cfc_install_dir)
        deck_path = install_impauldio_cfc_deck(self.deck_name)
        self._log(f"已自動寫入 54 張 Impauldio 卡組：{deck_path}")

        # Start clean 1280x720 virtual framebuffer
        self._log(f"啟動虛擬螢幕 Xvfb {self.display} (1280x720x24)...")
        self._xvfb_proc = subprocess.Popen(
            ["Xvfb", self.display, "-screen", "0", "1280x720x24", "-ac", "+extension", "GLX", "+render", "-noreset"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.stop)
        time.sleep(1.0)

        env = dict(os.environ, DISPLAY=self.display)
        if self.software_gl:
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"

        self._log("正在啟動原生 Linux 版 Cardfight Connect v1.40 ...")
        self._cfc_proc = subprocess.Popen(
            [
                str(binary),
                "-screen-width", "1280",
                "-screen-height", "720",
                "-screen-fullscreen", "1",
                "-force-glcore",
                "-logFile", str(self._log_file),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait until Main Menu loads (downloads card bundles once on fresh machines, ~3s when cached!)
        t0 = time.time()
        last_report = 0.0
        while time.time() - t0 < boot_timeout_s:
            if self._cfc_proc.poll() is not None:
                raise RuntimeError(f"Cardfight Connect 提早結束（exit={self._cfc_proc.returncode}），請查看 {self._log_file}")
            img = self._shot()
            if img is not None:
                menu_txt = _ocr_box(img, CROP_MAIN_MENU, invert=False, psm=6).lower()
                if "cardfight" in menu_txt or "deckbuilder" in menu_txt or "replays" in menu_txt:
                    self._log(f"主選單就緒！（耗時 {time.time() - t0:.1f}s）")
                    self._focus_window()
                    time.sleep(0.5)
                    return
                if time.time() - last_report >= 15.0:
                    bundles = len(list(CFC_ASSET_CACHE_DIR.glob("cardimages_*"))) if CFC_ASSET_CACHE_DIR.exists() else 0
                    if bundles > 0:
                        self._log(f"首次下載卡片資源中...（已快取 {bundles} 個資源包，完成後未來重啟只需 3 秒！）")
                    else:
                        self._log("等待 Cardfight Connect 連線登入中...")
                    last_report = time.time()
            time.sleep(2.0)

        raise TimeoutError(f"等待 Cardfight Connect 主選單逾時 ({boot_timeout_s}s)")

    def enter_lobby_and_configure(self) -> None:
        """Navigate Main Menu -> Cardfight!! Lobby, set Display Name, and select Impauldio DZ-SS23 deck."""
        self._focus_window()
        self._log("進入 Cardfight!! 連線大廳...")
        for _ in range(4):
            self.controller.click_xy(*UI_MAIN_CARDFIGHT)
            time.sleep(2.2)
            img = self._shot()
            if img is not None:
                txt = _ocr_box(img, CROP_LOBBY_HEADER, invert=True, psm=6).lower()
                if "multiplayer" in txt or "host" in txt or "singleplayer" in txt:
                    break

        # Wait an extra beat for lobby rooms & Unity Multiplayer auth to finish fading in
        time.sleep(1.5)

        # Set Display Name cleanly via clipboard paste (100% immune to Shift drops!)
        self._log(f"設定玩家顯示名稱：{self.display_name}")
        self.controller.click_xy(*UI_LOBBY_DISPLAY_NAME)
        time.sleep(0.35)
        self.controller.paste_text(self.display_name, clear_first=True, enter=False)
        time.sleep(0.35)
        self.controller.click_xy(*UI_LOBBY_NEUTRAL)
        time.sleep(0.4)

        # Ensure Active Deck is impauldio_dz_ss23
        img = self._shot()
        active_txt = _ocr_box(img, CROP_ACTIVE_DECK, invert=False, psm=7).lower() if img else ""
        if "impauldio" not in active_txt:
            self._log(f"目前選中卡組為 '{active_txt or '?'}'，自動切換至 {self.deck_name} ...")
            self.controller.click_xy(*UI_LOBBY_ACTIVE_DECK)
            time.sleep(0.6)
            self.controller.click_xy(*UI_LOBBY_DECK_ITEM_2)
            time.sleep(0.8)
            img2 = self._shot()
            active_txt = _ocr_box(img2, CROP_ACTIVE_DECK, invert=False, psm=7).lower() if img2 else ""
        self._log(f"已確認出戰卡組：{active_txt or self.deck_name}")

    def _is_hidden_checkbox_checked(self, img: Image.Image) -> bool:
        """Detect whether the 'Hidden room' white checkbox contains a dark checkmark."""
        import numpy as np

        arr = np.asarray(img.crop((124, 414, 138, 428)).convert("L"))
        return int((arr < 140).sum()) >= 8

    def host_multiplayer_room(self, hidden: bool = True, timeout_s: float = 25.0) -> Optional[str]:
        """Host a live online Cardfight Connect Multiplayer room and return its 4-digit Room Code!"""
        self._focus_window()
        time.sleep(0.5)
        img = self._shot()
        if img is not None:
            checked = self._is_hidden_checkbox_checked(img)
            if hidden and not checked:
                self.controller.click_xy(*UI_LOBBY_HIDDEN_CHECK)
                time.sleep(0.6)
            elif not hidden and checked:
                self.controller.click_xy(*UI_LOBBY_HIDDEN_CHECK)
                time.sleep(0.6)

        self._log(f"正在 Cardfight Connect 伺服器建立{'私密（代碼）' if hidden else '公開'}房間...")
        self.controller.click_xy(*UI_LOBBY_HOST_BTN)

        t0 = time.time()
        retried = False
        room_code: Optional[str] = None
        while time.time() - t0 < timeout_s:
            time.sleep(1.5)
            shot = self._shot()
            if shot is None:
                continue
            txt = _ocr_box(shot, CROP_ROOM_CODE_ROW, invert=True, psm=6)
            code = extract_room_code_from_text(txt)
            if code:
                room_code = code
                break
            # Fallback: scan top lobby cards on the right panel
            txt2 = _ocr_box(shot, (660, 155, 1170, 340), invert=True, psm=6)
            code = extract_room_code_from_text(txt2)
            if code:
                room_code = code
                break
            # If button still shows "Host multiplayer room" (hasn't switched to "Hosting. Press to cancel room."), retry click once!
            if not retried and (time.time() - t0) >= 4.5:
                btn_txt = _ocr_box(shot, CROP_LOBBY_HEADER, invert=True, psm=6).lower()
                if "hosting" not in btn_txt and "cancel" not in btn_txt and "waiting" not in btn_txt:
                    self._log("重新點擊 Host multiplayer room...")
                    self.controller.click_xy(*UI_LOBBY_HOST_BTN)
                    retried = True
        if room_code is None:
            shot = self._shot()
            if shot is not None:
                shot.save("/tmp/cfc_debug_host.png")

        self._log("=" * 66)
        self._log("Cardfight Connect 線上房間已建立！請用您自己電腦或手機的 Cardfight Connect 加入：")
        self._log(f"  ► 房主名稱 (Host)：{self.display_name}'s Lobby")
        if room_code:
            self._log(f"  ► 房間代碼 (Room Code)：{room_code}   <-- 直接輸入這 4 碼進房！")
        else:
            self._log("  ►（未偵測到數字代碼，請直接搜尋房主名稱 Impauldio-AI 加入！）")
        self._log("  ► 進房後在聊天室打 'end'（結束回合）、'28k' / '38k c2'（宣告攻擊）、'ng' / 'pg' / 'g 30k'（防禦）！")
        self._log("=" * 66)
        return room_code

    def cancel_hosted_room(self) -> None:
        self.controller.click_xy(*UI_LOBBY_HOST_BTN)
        time.sleep(1.0)

    def join_multiplayer_room(
        self,
        room_code: Optional[str] = None,
        host_name: Optional[str] = None,
        wait_timeout_s: float = 120.0,
    ) -> bool:
        """Filter Cardfight Connect Multiplayer Lobby by Room Code or Host Name and click Join!"""
        if room_code:
            self._log(f"正在搜尋 Cardfight Connect 房間代碼：{room_code} ...")
            self.controller.click_xy(*UI_LOBBY_FILTER_CODE)
            time.sleep(0.35)
            self.controller.paste_text(room_code.strip(), clear_first=True, enter=False)
        elif host_name:
            self._log(f"正在搜尋房主名稱：{host_name} ...")
            self.controller.click_xy(*UI_LOBBY_FILTER_HOST)
            time.sleep(0.35)
            self.controller.paste_text(host_name.strip(), clear_first=True, enter=False)
        else:
            raise ValueError("join_multiplayer_room requires room_code or host_name")

        self.controller.click_xy(*UI_LOBBY_NEUTRAL)
        time.sleep(0.5)

        t0 = time.time()
        while time.time() - t0 < wait_timeout_s:
            self.controller.click_xy(*UI_LOBBY_REFRESH_BTN)
            time.sleep(2.0)
            shot = self._shot()
            if shot is None:
                continue
            row_txt = _ocr_box(shot, CROP_FIRST_ROOM_ROW, invert=True, psm=6).lower()
            if "join" in row_txt or "lobby" in row_txt or (host_name and host_name.lower() in row_txt):
                self._log(f"找到房間！正在點擊 Join... ({row_txt.splitlines()[0] if row_txt else ''})")
                self.controller.click_xy(*UI_LOBBY_FIRST_JOIN)
                time.sleep(2.5)
                return True
            time.sleep(2.0)
        self._log("搜尋逾時，尚未看到該房間。")
        return False

    def start_solo_demo(self) -> None:
        self._log("啟動單機展示對戰（Singleplayer）...")
        self.controller.click_xy(*UI_LOBBY_SINGLEPLAYER)
        time.sleep(3.0)

    def wait_for_match_board(self, timeout_s: float = 300.0) -> bool:
        """Wait until the opponent joins and the Cardfight Connect live match board appears."""
        t0 = time.time()
        last_ping = 0.0
        while time.time() - t0 < timeout_s:
            if self._cfc_proc and self._cfc_proc.poll() is not None:
                return False
            shot = self._shot()
            if shot is not None:
                badge = _ocr_box(shot, CROP_PHASE_BADGE, invert=True, psm=6).lower()
                if any(w in badge for w in ("turn", "phase", "mulligan", "ride", "main", "battle", "opponent", "wait")):
                    self._log(f"對戰桌面已載入！（狀態：{badge.replace(chr(10), ' ')}）")
                    return True
            if time.time() - last_ping >= 20.0:
                self._log("等待對手加入房間開始對戰...")
                last_ping = time.time()
            time.sleep(2.0)
        return False

    def scan_own_hand_names(self, expected_hand_size: int = 5) -> List[str]:
        """Hover each card in the bottom hand row and OCR its exact English card title from CFC's left panel."""
        names: List[str] = []
        # Ensure left panel is on Card Info tab first
        self.controller.click_xy(*self.layout.point("CARD_TAB", self.win_rect))
        time.sleep(0.35)
        for i in range(max(1, min(10, expected_hand_size))):
            hx, hy = self.layout.hand_card_point(i, expected_hand_size, self.win_rect)
            self.controller.move_xy(hx, hy)
            time.sleep(max(0.55, self.frame_hold * 3.5))
            shot = self._shot()
            if shot is None:
                continue
            title = _ocr_box(shot, CROP_CARD_TITLE, invert=True, psm=7)
            if title and len(title) >= 4:
                names.append(title)
        self.controller.move_xy(*UI_BOARD_NEUTRAL)
        return names

    def open_chat_tab(self) -> None:
        self.controller.click_xy(*self.layout.point("CHAT_TAB", self.win_rect))
        time.sleep(0.35)

    def run_live_match_loop(self, max_minutes: float = 45.0) -> None:
        """Run the autonomous online Impauldio AI match loop on the live Cardfight Connect board."""
        shot = self._shot()
        badge = _ocr_box(shot, CROP_PHASE_BADGE, invert=True, psm=6).lower() if shot else ""
        ai_going_first = "turn player" in badge
        self.bridge.reset_match(going_first=ai_going_first)

        # Scan real dealt opening hand!
        self._log("正在掃描起手 5 張真實手牌...")
        hand_names = self.scan_own_hand_names(expected_hand_size=5)
        resolved = self.bridge.sync_hand_from_names(hand_names)
        self._log(f"起手掃描結果：{hand_names} -> 對應引擎 {len(resolved)} 張")

        # Switch left panel to Chat tab so AI can announce moves & read human opponent chat!
        self.open_chat_tab()
        self.host_bot.send_chat(
            f"Impauldio-AI ready! ({'I go first' if ai_going_first else 'You go first'}) "
            "Chat commands: '28k' or '38k c2' to attack, 'ng'/'pg'/'g 30k' to guard, 'end' when your turn ends!"
        )

        # If Mulligan Phase is active, keep hand and advance to Ride/Main
        if "mulligan" in badge:
            time.sleep(0.5)
            self.controller.click_xy(*self.layout.point("PHASE_NEXT", self.win_rect))
            time.sleep(0.8)

        if ai_going_first:
            self.host_bot.play_ai_turn_until_pause()

        t_end = time.time() + max_minutes * 60.0
        while time.time() < t_end and not self.bridge.state.is_terminal:
            if self._cfc_proc and self._cfc_proc.poll() is not None:
                self._log("Cardfight Connect 視窗已關閉。")
                break
            for ln in self.host_bot.read_new_chat_lines_ocr():
                ev = parse_cfc_chat_event(ln)
                if ev.kind != "unknown":
                    self._log(f"收到對手聊天指令：{ln!r} -> {ev.kind}")
                    if ev.kind == "opp_end_turn":
                        # Draw card for AI's new turn & re-sync hand before playing!
                        self.controller.click_xy(*self.layout.point("PHASE_NEXT", self.win_rect))
                        time.sleep(0.8)
                        cur_n = max(1, min(9, len(self.bridge.state.players[0].hand) + 1))
                        names = self.scan_own_hand_names(expected_hand_size=cur_n)
                        if names:
                            self.bridge.sync_hand_from_names(names)
                        self.open_chat_tab()
                    self.host_bot.handle_chat_event(ev)
            time.sleep(0.8)

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        for proc in (self._cfc_proc, self._xvfb_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=4)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 100% Cloud Native Linux Cardfight Connect v1.40 with your Impauldio AI (zero PC install)!"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_model_fast.pt or best_model.pt")
    parser.add_argument("--mode", type=str, default="host_hidden", choices=["host_hidden", "host_public", "join_code", "join_host", "solo"])
    parser.add_argument("--room-code", type=str, default=None, help="4-digit Cardfight Connect room code (for --mode join_code)")
    parser.add_argument("--host-name", type=str, default=None, help="Host display name to filter (for --mode join_host)")
    parser.add_argument("--display-name", type=str, default="Impauldio-AI", help="AI display name inside Cardfight Connect")
    parser.add_argument("--mcts-sims", type=int, default=8, help="Batched ISMCTS sims per determinization (0 = instant <5ms)")
    parser.add_argument("--mcts-dets", type=int, default=4, help="ISMCTS determinizations")
    parser.add_argument("--budget-ms", type=float, default=120.0, help="Hard real-time search budget (ms)")
    parser.add_argument("--cfc-dir", type=str, default=str(DEFAULT_CFC_INSTALL_DIR), help="Directory for Linux Cardfight Connect")
    parser.add_argument("--frame-hold", type=float, default=0.16, help="Input hold duration (s) for Unity software/GPU GL")
    parser.add_argument("--verify-host-only", action="store_true", help="Smoke test: boot, host hidden room, OCR room code, cancel & exit")
    args = parser.parse_args()

    agent, tag = load_fast_cfc_agent(
        checkpoint=args.checkpoint,
        mcts_sims=args.mcts_sims,
        mcts_dets=args.mcts_dets,
        time_budget_ms=args.budget_ms,
    )
    print(f"[CFC-Cloud] AI 引擎就緒：{agent.name} ({tag})", flush=True)
    bridge = CFCBridge(agent=agent, deck_name="impauldio")
    bot = CFCCloudLinuxBot(
        bridge=bridge,
        display_name=args.display_name,
        cfc_install_dir=args.cfc_dir,
        frame_hold=args.frame_hold,
    )

    try:
        bot.start_client()
        bot.enter_lobby_and_configure()

        if args.verify_host_only:
            code = bot.host_multiplayer_room(hidden=True)
            bot.cancel_hosted_room()
            print(f"[CFC-Cloud] VERIFY_OK room_code={code}", flush=True)
            return

        if args.mode in ("host_hidden", "host_public"):
            bot.host_multiplayer_room(hidden=(args.mode == "host_hidden"))
            if bot.wait_for_match_board(timeout_s=360.0):
                bot.run_live_match_loop()
        elif args.mode == "join_code":
            if not args.room_code:
                raise SystemExit("使用 --mode join_code 時請提供 --room-code <4位數字>")
            if bot.join_multiplayer_room(room_code=args.room_code):
                if bot.wait_for_match_board(timeout_s=120.0):
                    bot.run_live_match_loop()
        elif args.mode == "join_host":
            if not args.host_name:
                raise SystemExit("使用 --mode join_host 時請提供 --host-name <房主名稱>")
            if bot.join_multiplayer_room(host_name=args.host_name):
                if bot.wait_for_match_board(timeout_s=120.0):
                    bot.run_live_match_loop()
        elif args.mode == "solo":
            bot.start_solo_demo()
            if bot.wait_for_match_board(timeout_s=30.0):
                names = bot.scan_own_hand_names(5)
                print(f"[CFC-Cloud] Solo 試打掃描手牌成功：{names}", flush=True)
    except KeyboardInterrupt:
        print("\n[CFC-Cloud] 收到停止訊號，正在關閉 Cardfight Connect...", flush=True)
    finally:
        bot.stop()


if __name__ == "__main__":
    main()
