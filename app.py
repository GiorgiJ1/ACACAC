import customtkinter as ctk

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import RunningMode

import math
import time
from datetime import datetime
from PIL import Image

import threading
import requests
import zipfile
import io
import csv
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple

from google.transit import gtfs_realtime_pb2


# ---------------- CONFIG ----------------
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

WIDTH = 1024
HEIGHT = 600

# ---------------- VISUAL THEME (UI ONLY) ----------------
FONT = "Segoe UI"

BG = "#F5F7FB"
SURFACE = "#FFFFFF"
SURFACE_2 = "#F1F4FA"
BORDER = "#E6EAF2"
BORDER_STRONG = "#D7DDEA"

BRAND = "#7A0019"
BRAND_2 = "#8C0B28"
ACCENT = "#00C2FF"
ACCENT_2 = "#4DD9FF"
TEXT = "#0F172A"
MUTED = "#64748B"
GOOD = "#16A34A"
WARN = "#F59E0B"

BLUE = "#2962FF"
SOFT_TILE_HOVER = "#F3F6FD"


# ---------------- LIVE API CONFIG (Riga Satiksme) ----------------
GTFS_ZIP_URL = "https://saraksti.rigassatiksme.lv/gtfs.zip"
GTFS_RT_VEHICLES_URL = "https://saraksti.rigassatiksme.lv/vehicle_positions.pb"

LIVE_ROUTES = ["3", "7"]


# ---------------- GESTURE DETECTOR ----------------
class GestureDetector:
    """
    Cursor: index fingertip (8).
    Click gesture: thumb tip (4) overlaps index tip (8)
      ratio = distance(thumb_tip, index_tip) / hand_width
      hand_width ≈ distance(index MCP(5), pinky MCP(17))
    """

    def __init__(
        self,
        camera_index=0,
        model_path="hand_landmarker.task",
        num_hands=1,
        min_hand_detection_conf=0.6,
        min_hand_presence_conf=0.6,
        min_tracking_conf=0.6,
        cam_width=640,
        cam_height=480,
    ):
        base = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_conf,
            min_hand_presence_confidence=min_hand_presence_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)

        self._last_ts_ms = 0

    def _timestamp_ms(self) -> int:
        ts = int(time.time() * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def get_hand(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None, None, False

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(mp.ImageFormat.SRGB, rgb)

        ts_ms = self._timestamp_ms()
        result = self.detector.detect_for_video(image, ts_ms)

        presence = False
        cursor_norm = None
        overlap_ratio = None

        if result.hand_landmarks:
            presence = True
            lm = result.hand_landmarks[0]

            ix, iy = lm[8].x, lm[8].y
            cursor_norm = (ix, iy)

            tx, ty = lm[4].x, lm[4].y
            tip_dist = math.hypot(ix - tx, iy - ty)

            hx1, hy1 = lm[5].x, lm[5].y
            hx2, hy2 = lm[17].x, lm[17].y
            hand_width = math.hypot(hx1 - hx2, hy1 - hy2) + 1e-6

            overlap_ratio = tip_dist / hand_width

        return frame, cursor_norm, overlap_ratio, presence

    def release(self):
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass


# ---------------- LIVE TRANSIT CLIENT ----------------
@dataclass
class LiveRouteStats:
    vehicles: int = 0
    last_update_ts: float = 0.0


class RigaLiveClient:
    def __init__(self, session: Optional[requests.Session] = None, timeout_s: float = 6.0):
        self.session = session or requests.Session()
        self.timeout_s = timeout_s

        self.route_short: Dict[str, str] = {}
        self.trip_route: Dict[str, str] = {}

        self.stats: Dict[str, LiveRouteStats] = {r: LiveRouteStats() for r in LIVE_ROUTES}

        self._lock = threading.Lock()
        self._stop = False
        self._thread: Optional[threading.Thread] = None

        self._gtfs_loaded = False
        self._last_gtfs_load = 0.0

        self.last_error: str = ""

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def get_snapshot(self) -> Dict[str, LiveRouteStats]:
        with self._lock:
            return {k: LiveRouteStats(v.vehicles, v.last_update_ts) for k, v in self.stats.items()}

    def get_status(self) -> Tuple[bool, str]:
        with self._lock:
            ok = (self.last_error == "")
            return ok, (self.last_error or "OK")

    def _load_gtfs_if_needed(self):
        now = time.time()
        if self._gtfs_loaded and (now - self._last_gtfs_load) < 24 * 3600:
            return

        r = self.session.get(GTFS_ZIP_URL, timeout=self.timeout_s)
        r.raise_for_status()

        z = zipfile.ZipFile(io.BytesIO(r.content))

        routes_map: Dict[str, str] = {}
        with z.open("routes.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                rid = row.get("route_id", "")
                rsn = (row.get("route_short_name") or "").strip()
                if rid and rsn:
                    routes_map[rid] = rsn

        trip_map: Dict[str, str] = {}
        with z.open("trips.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                tid = row.get("trip_id", "")
                rid = row.get("route_id", "")
                if tid and rid:
                    trip_map[tid] = rid

        with self._lock:
            self.route_short = routes_map
            self.trip_route = trip_map
            self._gtfs_loaded = True
            self._last_gtfs_load = now

    def _poll_vehicle_positions(self):
        feed = gtfs_realtime_pb2.FeedMessage()
        r = self.session.get(GTFS_RT_VEHICLES_URL, timeout=self.timeout_s)
        r.raise_for_status()
        feed.ParseFromString(r.content)

        counts: Dict[str, int] = {r: 0 for r in LIVE_ROUTES}

        for ent in feed.entity:
            if not ent.HasField("vehicle"):
                continue
            veh = ent.vehicle

            route_id = ""
            trip_id = ""
            if veh.HasField("trip"):
                if veh.trip.route_id:
                    route_id = veh.trip.route_id
                if veh.trip.trip_id:
                    trip_id = veh.trip.trip_id

            if (not route_id) and trip_id:
                route_id = self.trip_route.get(trip_id, "")

            if not route_id:
                continue

            short = self.route_short.get(route_id, "")
            if short in counts:
                counts[short] += 1

        now = time.time()
        with self._lock:
            for short, c in counts.items():
                st = self.stats.get(short) or LiveRouteStats()
                st.vehicles = c
                st.last_update_ts = now
                self.stats[short] = st

    def _worker(self):
        while not self._stop:
            try:
                self._load_gtfs_if_needed()
                self._poll_vehicle_positions()
                with self._lock:
                    self.last_error = ""
            except Exception as e:
                with self._lock:
                    self.last_error = str(e)[:160]
            time.sleep(2.0)


# ---------------- UI HELPERS ----------------
class GlassCard(ctk.CTkFrame):
    """Soft surface card with consistent border."""
    def __init__(self, parent, radius=22, pad=0, **kwargs):
        super().__init__(
            parent,
            fg_color=kwargs.get("fg_color", SURFACE),
            corner_radius=radius,
            border_width=1,
            border_color=kwargs.get("border_color", BORDER),
        )
        if pad:
            self.pack(padx=pad, pady=pad)


class HeroBanner(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BRAND, corner_radius=26, height=120, border_width=1, border_color="#5E0014")
        self.pack(fill="x", padx=22, pady=(18, 12))
        self.pack_propagate(False)

        inner = ctk.CTkFrame(self, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=18, pady=16)

        icon_box = ctk.CTkFrame(inner, fg_color=BRAND_2, corner_radius=20, width=72, height=72)
        icon_box.pack(side="left")
        icon_box.pack_propagate(False)
        ctk.CTkLabel(icon_box, text="🌆", font=(FONT, 30), text_color="white").place(relx=0.5, rely=0.5, anchor="center")

        text_col = ctk.CTkFrame(inner, fg_color="transparent")
        text_col.pack(side="left", padx=16)

        ctk.CTkLabel(text_col, text="CityFlow Riga", font=(FONT, 22, "bold"), text_color="white").pack(anchor="w")
        ctk.CTkLabel(
            text_col,
            text="Live routes • Trip planning • Tourist help • Gesture control",
            font=(FONT, 13),
            text_color="#F3F4F6",
        ).pack(anchor="w", pady=(6, 0))

        self.toggle = ctk.CTkButton(
            inner,
            text="Gesture Enabled" if app.gesture_enabled else "Show Palm to Enable",
            fg_color=WARN,
            hover_color="#EAA300",
            text_color="white",
            corner_radius=18,
            height=40,
            font=(FONT, 12, "bold"),
            command=app.toggle_gesture,
        )
        self.toggle.pack(side="right")
        app.register_gesture_button(self.toggle)
        self._app = app

    def refresh(self):
        self.toggle.configure(text="Gesture Enabled" if self._app.gesture_enabled else "Show Palm to Enable")


class TopBar(ctk.CTkFrame):
    def __init__(self, parent, app, title, subtitle=None):
        super().__init__(parent, fg_color="transparent")
        self.pack(fill="x", padx=22, pady=(18, 10))

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left")

        self.back_btn = ctk.CTkButton(
            left,
            text="← Back",
            width=172,
            height=54,
            font=(FONT, 15, "bold"),
            fg_color=BRAND,
            hover_color=BRAND_2,
            corner_radius=18,
            command=app.go_back,
        )
        self.back_btn.pack(side="left", padx=(0, 12))
        app.register_gesture_button(self.back_btn)

        self.home_btn = ctk.CTkButton(
            left,
            text="🏠 Home",
            width=172,
            height=54,
            font=(FONT, 15, "bold"),
            fg_color=GOOD,
            hover_color="#13863F",
            corner_radius=18,
            command=lambda: app.show(HomePage),
        )
        self.home_btn.pack(side="left")
        app.register_gesture_button(self.home_btn)

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.pack(side="right")

        ctk.CTkLabel(right, text=title, font=(FONT, 24, "bold"), text_color=TEXT).pack(anchor="e")
        if subtitle:
            ctk.CTkLabel(right, text=subtitle, font=(FONT, 12), text_color=MUTED).pack(anchor="e", pady=(2, 0))


class Chip(ctk.CTkButton):
    def __init__(self, parent, text, command):
        super().__init__(
            parent,
            text=text,
            height=36,
            corner_radius=18,
            fg_color=SURFACE_2,
            hover_color="#E8EEF8",
            text_color=TEXT,
            font=(FONT, 12, "bold"),
            border_width=1,
            border_color=BORDER,
            command=command,
        )


class Bubble(ctk.CTkFrame):
    def __init__(self, parent, text, is_user=False):
        super().__init__(parent, fg_color=("#E9F7FF" if is_user else SURFACE_2), corner_radius=18, border_width=1, border_color=BORDER)
        lbl = ctk.CTkLabel(self, text=text, justify="left", font=(FONT, 13), text_color=TEXT, wraplength=640)
        lbl.pack(padx=12, pady=12)


def make_info_card(parent, icon: str, title: str, lines: List[str], badge: Optional[str] = None):
    card = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=20, border_width=1, border_color=BORDER)
    card.pack(fill="x", pady=10)

    top = ctk.CTkFrame(card, fg_color="transparent")
    top.pack(fill="x", padx=16, pady=(14, 8))

    left = ctk.CTkFrame(top, fg_color="transparent")
    left.pack(side="left", fill="x", expand=True)

    ctk.CTkLabel(left, text=f"{icon}  {title}", font=(FONT, 16, "bold"), text_color=TEXT).pack(anchor="w")

    if badge:
        b = ctk.CTkFrame(top, fg_color=SURFACE_2, corner_radius=16, border_width=1, border_color=BORDER)
        b.pack(side="right")
        ctk.CTkLabel(b, text=badge, font=(FONT, 11, "bold"), text_color=MUTED).pack(padx=10, pady=6)

    body = ctk.CTkFrame(card, fg_color="transparent")
    body.pack(fill="x", padx=16, pady=(0, 14))

    text = "\n".join([f"• {x}" for x in lines])
    ctk.CTkLabel(body, text=text, font=(FONT, 13), text_color=TEXT, justify="left", wraplength=860).pack(anchor="w")

    return card


# ---------------- PAGES ----------------
class HomePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)

        self.hero = HeroBanner(self, app)

        center = ctk.CTkFrame(self, fg_color="transparent")
        center.pack(pady=(6, 0))

        ctk.CTkLabel(center, text="Welcome to Riga", font=(FONT, 34, "bold"), text_color=TEXT).pack()
        ctk.CTkLabel(center, text="🌿 Sustainable Smart City", font=(FONT, 14, "bold"), text_color=GOOD).pack(pady=(6, 0))

        grid = ctk.CTkFrame(self, fg_color="transparent")
        grid.pack(pady=22)

        self.tile_button(grid, "🚌", "Bus Routes", "Live vehicles & arrivals", lambda: app.show(BusRoutesPage), app).grid(row=0, column=0, padx=14, pady=12)
        self.tile_button(grid, "🗺️", "Trip Planner", "From A → B in one tap", lambda: app.show(TripPlannerPage), app).grid(row=0, column=1, padx=14, pady=12)
        self.tile_button(grid, "ℹ️", "Tourist Info", "Places, tips, safety", lambda: app.show(TouristInfoPage), app).grid(row=0, column=2, padx=14, pady=12)
        self.tile_button(grid, "🤖", "AI Assistant", "Instant preset answers", lambda: app.show(AIAssistantPage), app).grid(row=0, column=3, padx=14, pady=12)

        bottom = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0, height=78, border_width=1, border_color=BORDER)
        bottom.pack(side="bottom", fill="x")
        bottom.pack_propagate(False)

        left = ctk.CTkFrame(bottom, fg_color="transparent")
        left.pack(side="left", padx=18)

        self.lang_buttons = []
        for code, label in [("LV", "🇱🇻"), ("EN", "🇬🇧"), ("RU", "🇷🇺"), ("DE", "🇩🇪"), ("KO", "🇰🇷"), ("FR", "🇫🇷"), ("ES", "🇪🇸")]:
            b = ctk.CTkButton(
                left,
                text=f"{label} {code}",
                width=78,
                height=44,
                corner_radius=16,
                fg_color=SURFACE_2,
                hover_color="#E8EEF8",
                text_color=TEXT,
                font=(FONT, 12, "bold"),
                border_width=1,
                border_color=BORDER,
                command=lambda c=code: self.set_lang(c),
            )
            b.pack(side="left", padx=6)
            app.register_gesture_button(b)
            self.lang_buttons.append((code, b))

        right = ctk.CTkFrame(bottom, fg_color="transparent")
        right.pack(side="right", padx=18)

        self.clock_lbl = ctk.CTkLabel(right, text="", font=(FONT, 28, "bold"), text_color=TEXT)
        self.clock_lbl.pack(anchor="e")
        self.date_lbl = ctk.CTkLabel(right, text="", font=(FONT, 12), text_color=MUTED)
        self.date_lbl.pack(anchor="e")

        self.set_lang("EN")
        self._tick_clock()

    def tile_button(self, parent, icon, title, subtitle, command, app):
        b = ctk.CTkButton(
            parent,
            text=f"{icon}\n\n{title}\n{subtitle}",
            width=220,
            height=188,
            corner_radius=24,
            fg_color=SURFACE,
            hover_color=SOFT_TILE_HOVER,
            border_width=1,
            border_color=BORDER,
            text_color=TEXT,
            font=(FONT, 15, "bold"),
            command=command,
        )
        app.register_gesture_button(b)
        return b

    def set_lang(self, code):
        for c, b in self.lang_buttons:
            if c == code:
                b.configure(fg_color=BRAND, text_color="white", hover_color=BRAND_2, border_color=BRAND)
            else:
                b.configure(fg_color=SURFACE_2, text_color=TEXT, hover_color="#E8EEF8", border_color=BORDER)

    def _tick_clock(self):
        now = datetime.now()
        self.clock_lbl.configure(text=now.strftime("%H:%M"))
        self.date_lbl.configure(text=now.strftime("%a, %b %d"))
        self.after(1000, self._tick_clock)


class BusRoutesPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        TopBar(self, app, "Bus Routes", "Live vehicles on selected routes")

        content = GlassCard(self, radius=24, fg_color=SURFACE)
        content.pack(fill="both", expand=True, padx=22, pady=(10, 18))

        pad = ctk.CTkFrame(content, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=18)

        head = ctk.CTkFrame(pad, fg_color="transparent")
        head.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(head, text="Live feed", font=(FONT, 16, "bold"), text_color=TEXT).pack(side="left")
        self.last_update_lbl = ctk.CTkLabel(head, text="Last update: --:--:--", font=(FONT, 12), text_color=MUTED)
        self.last_update_lbl.pack(side="right")

        self.card3 = self.route_card(pad, "3", "Jugla")
        self.card3.pack(fill="x", pady=10)

        self.card7 = self.route_card(pad, "7", "Āgenskalns")
        self.card7.pack(fill="x", pady=10)

        self.status_lbl = ctk.CTkLabel(pad, text="", font=(FONT, 12, "bold"), text_color=MUTED)
        self.status_lbl.pack(anchor="w", pady=(14, 0))

        self.set_live_stats({"3": LiveRouteStats(), "7": LiveRouteStats()}, ok=True, status="OK")

    def route_card(self, parent, number, name):
        frame = ctk.CTkFrame(parent, fg_color="#EEF6FF", corner_radius=20, height=92, border_width=1, border_color=BORDER)
        frame.pack_propagate(False)

        badge = ctk.CTkFrame(frame, fg_color=BLUE, corner_radius=20, width=60, height=60)
        badge.pack(side="left", padx=16, pady=16)
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text=str(number), text_color="white", font=(FONT, 18, "bold")).place(relx=0.5, rely=0.5, anchor="center")

        mid = ctk.CTkFrame(frame, fg_color="transparent")
        mid.pack(side="left", pady=12)

        ctk.CTkLabel(mid, text=name, font=(FONT, 16, "bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(mid, text="🟢 Live", font=(FONT, 12, "bold"), text_color=GOOD).pack(anchor="w", pady=(5, 0))

        right = ctk.CTkFrame(frame, fg_color="transparent")
        right.pack(side="right", padx=18)

        main = ctk.CTkLabel(right, text="…", font=(FONT, 18, "bold"), text_color=BRAND)
        main.pack(anchor="e")

        sub = ctk.CTkLabel(right, text="", font=(FONT, 12), text_color=MUTED)
        sub.pack(anchor="e", pady=(2, 0))

        frame._main = main
        frame._sub = sub
        return frame

    def set_live_stats(self, stats: Dict[str, LiveRouteStats], ok: bool = True, status: str = "OK"):
        s3 = stats.get("3", LiveRouteStats())
        s7 = stats.get("7", LiveRouteStats())

        self.card3._main.configure(text=f"{s3.vehicles} vehicles")
        self.card3._sub.configure(text="active now")

        self.card7._main.configure(text=f"{s7.vehicles} vehicles")
        self.card7._sub.configure(text="active now")

        latest = max(s3.last_update_ts, s7.last_update_ts)
        if latest > 0:
            self.last_update_lbl.configure(text="Last update: " + time.strftime("%H:%M:%S", time.localtime(latest)))
        else:
            self.last_update_lbl.configure(text="Last update: --:--:--")

        if ok:
            self.status_lbl.configure(text="✅ Live API: OK", text_color=GOOD)
        else:
            self.status_lbl.configure(text=f"⚠️ Live API issue: {status}", text_color=WARN)

        
def make_route_result(parent, from_stop, to_stop):
    # Clear previous results safely
    for w in parent.winfo_children():
        try:
            w.destroy()
        except Exception:
            pass

    # Header
    header = ctk.CTkFrame(parent, fg_color="transparent")
    header.pack(fill="x", pady=(0, 10))

    ctk.CTkLabel(header, text="Trip Route", font=(FONT, 16, "bold"), text_color=TEXT).pack(side="left")

    ctk.CTkLabel(
        header,
        text="🕒 12 min   🚶 1200 m",
        font=(FONT, 12, "bold"),
        text_color=BRAND
    ).pack(side="right")

    # Map placeholder
    map_card = ctk.CTkFrame(
        parent,
        fg_color=SURFACE_2,
        corner_radius=18,
        height=180,
        border_width=1,
        border_color=BORDER
    )
    map_card.pack(fill="x", pady=(0, 12))
    map_card.pack_propagate(False)

    ctk.CTkLabel(
        map_card,
        text="🗺️ Route Map\n(Embed real map later)",
        font=(FONT, 14, "bold"),
        text_color=MUTED
    ).place(relx=0.5, rely=0.5, anchor="center")

    # Steps
    steps = [
        ("🚶", f"Walk to {from_stop} stop", "2 min"),
        ("🚌", f"Take bus to {to_stop}", "12 min"),
        ("🚶", f"Walk to {to_stop}", "5 min"),
    ]

    for icon, title, t in steps:
        row = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=16, border_width=1, border_color=BORDER)
        row.pack(fill="x", pady=6)

        left = ctk.CTkFrame(row, fg_color="transparent")
        left.pack(side="left", padx=14, pady=10)
        ctk.CTkLabel(left, text=icon, font=(FONT, 20)).pack()

        mid = ctk.CTkFrame(row, fg_color="transparent")
        mid.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(mid, text=title, font=(FONT, 14, "bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(mid, text=t, font=(FONT, 12), text_color=MUTED).pack(anchor="w")


class TripPlannerPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        TopBar(self, app, "Trip Planner", "Pick stops and plan")

        content = GlassCard(self, radius=24, fg_color=SURFACE)
        content.pack(fill="both", expand=True, padx=22, pady=(10, 18))

        pad = ctk.CTkFrame(content, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=18)

        card = ctk.CTkFrame(pad, fg_color=SURFACE_2, corner_radius=22, border_width=1, border_color=BORDER)
        card.pack(fill="x", pady=(0, 14))

        card_in = ctk.CTkFrame(card, fg_color="transparent")
        card_in.pack(fill="x", padx=18, pady=18)

        self.from_values = ["Central Market", "Old Town", "Airport (RIX)", "Freedom Monument", "Alberta iela"]
        self.to_values = ["Jugla", "Āgenskalns", "Mežaparks", "Riga Castle", "Ziepniekkalns", "Central Station"]

        ctk.CTkLabel(card_in, text="From", font=(FONT, 13, "bold"), text_color=MUTED).pack(anchor="w")
        self.from_cb = ctk.CTkComboBox(card_in, values=self.from_values)
        self.from_cb.set(self.from_values[0])
        self.from_cb.pack(fill="x", pady=(8, 0))

        ctk.CTkLabel(card_in, text="To", font=(FONT, 13, "bold"), text_color=MUTED).pack(anchor="w", pady=(14, 0))
        self.to_cb = ctk.CTkComboBox(card_in, values=self.to_values)
        self.to_cb.set(self.to_values[0])
        self.to_cb.pack(fill="x", pady=(8, 0))

        row = ctk.CTkFrame(pad, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))

        swap_btn = ctk.CTkButton(
            row,
            text="⇄ Swap",
            width=180,
            height=50,
            corner_radius=18,
            fg_color=SURFACE_2,
            hover_color="#E8EEF8",
            text_color=TEXT,
            font=(FONT, 14, "bold"),
            border_width=1,
            border_color=BORDER,
            command=self.swap,
        )
        swap_btn.pack(side="left")
        app.register_gesture_button(swap_btn)

        self.plan_btn = ctk.CTkButton(
            row,
            text="✨ Plan trip",
            height=50,
            corner_radius=18,
            fg_color=BRAND,
            hover_color=BRAND_2,
            font=(FONT, 16, "bold"),
            command=self.plan,
        )
        self.plan_btn.pack(side="right", fill="x", expand=True, padx=(12, 0))
        app.register_gesture_button(self.plan_btn)

        quick = ctk.CTkFrame(pad, fg_color="transparent")
        quick.pack(fill="x", pady=(6, 0))
        ctk.CTkLabel(quick, text="Quick trips", font=(FONT, 13, "bold"), text_color=MUTED).pack(anchor="w")

        chips = ctk.CTkFrame(pad, fg_color="transparent")
        chips.pack(fill="x", pady=(8, 0))

        presets = [
            ("Central Market → Old Town", ("Central Market", "Riga Castle")),
            ("Old Town → Alberta iela", ("Old Town", "Alberta iela")),
            ("Central Station → Airport", ("Central Station", "Airport (RIX)")),
            ("Freedom Monument → Mežaparks", ("Freedom Monument", "Mežaparks")),
        ]
        for label, (a, b) in presets:
            ch = Chip(chips, label, command=lambda aa=a, bb=b: self.set_preset(aa, bb))
            ch.pack(side="left", padx=8, pady=6)
            app.register_gesture_button(ch)

        self.result = ctk.CTkFrame(pad, fg_color=SURFACE, corner_radius=22, border_width=1, border_color=BORDER)
        self.result.pack(fill="both", expand=True, pady=(14, 0))
        self.result_in = ctk.CTkFrame(self.result, fg_color="transparent")
        self.result_in.pack(fill="both", expand=True, padx=16, pady=16)

        # Initial placeholder
        ctk.CTkLabel(
            self.result_in,
            text="Pick From/To and press Plan.",
            font=(FONT, 14),
            text_color=MUTED
        ).pack(anchor="w")

    def swap(self):
        a = self.from_cb.get()
        b = self.to_cb.get()
        self.from_cb.set(b if b in self.from_values else self.from_values[0])
        self.to_cb.set(a if a in self.to_values else self.to_values[0])

    def set_preset(self, a, b):
        if a in self.from_values:
            self.from_cb.set(a)
        if b in self.to_values:
            self.to_cb.set(b)
        self.plan()

    def plan(self):
        a = self.from_cb.get()
        b = self.to_cb.get()

        # Rich route UI (no text label updates, no crashes)
        make_route_result(self.result_in, a, b)



class TouristInfoPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        TopBar(self, app, "Tourist Info", "Food • Attractions • Safety (with search)")

        content = GlassCard(self, radius=24, fg_color=SURFACE)
        content.pack(fill="both", expand=True, padx=22, pady=(10, 18))

        pad = ctk.CTkFrame(content, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=18)

        # top controls
        controls = ctk.CTkFrame(pad, fg_color="transparent")
        controls.pack(fill="x", pady=(0, 10))

        self.search = ctk.CTkEntry(
            controls,
            placeholder_text="Search (e.g. market, museum, pizza, emergency...)",
            height=44,
            corner_radius=16,
        )
        self.search.pack(side="left", fill="x", expand=True)
        app.register_gesture_button(self.search)

        self.clear_btn = ctk.CTkButton(
            controls,
            text="Clear",
            width=120,
            height=44,
            corner_radius=16,
            fg_color=SURFACE_2,
            hover_color="#E8EEF8",
            text_color=TEXT,
            font=(FONT, 13, "bold"),
            border_width=1,
            border_color=BORDER,
            command=self.clear_search,
        )
        self.clear_btn.pack(side="left", padx=(10, 0))
        app.register_gesture_button(self.clear_btn)

        tabs = ctk.CTkFrame(pad, fg_color="transparent")
        tabs.pack(fill="x", pady=(0, 10))

        self.active = ctk.StringVar(value="Food")

        self.tab_btns = {}
        for name in ["Food", "Attractions", "Safety", "Tips"]:
            b = ctk.CTkButton(
                tabs,
                text=name,
                height=40,
                corner_radius=18,
                fg_color=(BRAND if name == "Food" else SURFACE_2),
                hover_color=(BRAND_2 if name == "Food" else "#E8EEF8"),
                text_color=("white" if name == "Food" else TEXT),
                font=(FONT, 13, "bold"),
                border_width=1,
                border_color=(BRAND if name == "Food" else BORDER),
                command=lambda n=name: self.set_tab(n),
            )
            b.pack(side="left", padx=8)
            app.register_gesture_button(b)
            self.tab_btns[name] = b

        self.scroll = ctk.CTkScrollableFrame(pad, fg_color="transparent", corner_radius=0)
        self.scroll.pack(fill="both", expand=True)

        # data
        self.items = {
            "Food": [
                ("🛒", "Riga Central Market", ["Huge local market in historic hangars: smoked fish, rye bread, pastries.", "Best for cheap + authentic bites.", "Go in the morning for fresher selection."], "Local"),
                ("🍺", "Folkklubs Ala Pagrabs", ["Latvian food + beer, very popular vibe.", "Often live folk music in the evening."], "Old Town"),
                ("🍽️", "LIDO (Latvian cafeteria style)", ["Good budget Latvian meals, fast service.", "Try grey peas with bacon, soups, potato dishes."], "Budget"),
                ("🏰", "Rozengrāls (medieval restaurant)", ["Iconic medieval interior in Old Town.", "Great for tourists + photos; book if busy."], "Experience"),
                ("🥟", "XL Pelmeņi / dumpling spots", ["Quick and cheap dumplings (pelmeņi).", "Perfect when you want fast food but local."], "Fast"),
                ("☕", "Black Magic / Old Town cafés", ["Cozy cafés, desserts, hot drinks.", "Good break spot between sightseeing."], "Chill"),
            ],
            "Attractions": [
                ("🏛️", "Old Town (Vecrīga)", ["Walkable center: narrow streets, architecture, cafés.", "Best at sunset + evening lights."], "Must-see"),
                ("⭐", "Freedom Monument", ["Main Riga symbol and a classic photo spot.", "Respectful area; events and ceremonies happen."], "Iconic"),
                ("🎨", "Art Nouveau district (Alberta iela)", ["One of Riga’s most famous architecture streets.", "Perfect for photos; look up at façades."], "Photo"),
                ("🌳", "Mežaparks", ["Green park area: walking, relaxing, nature.", "Nice escape if you’re tired of city center."], "Nature"),
                ("🏰", "Riga Castle / river walk", ["Walk by Daugava river, views and calm vibes.", "Good route for a sunset stroll."], "Walk"),
                ("🧊", "Winter tip: ice + wind", ["Riga can get windy; layer up near the river.", "Warm shoes matter more than you think."], "Seasonal"),
            ],
            "Safety": [
                ("🆘", "Emergency number", ["Call 112 for emergencies in Latvia."], "112"),
                ("🚑", "Ambulance", ["Emergency medical assistance: 113."], "113"),
                ("🚓", "Police", ["Police: 110.", "For urgent help you can also use 112."], "110"),
                ("👮", "Tourist Police (Riga)", ["Tourist Police: +371 67181818 (help for tourists)."], "Riga"),
                ("💳", "Pickpocket basics", ["Keep your phone/wallet secure in crowded places.", "Avoid leaving bags on chairs in busy cafés."], "Basic"),
                ("🚕", "Taxi/app rides", ["Prefer official apps/companies.", "Check license/price if using street taxis."], "Smart"),
            ],
            "Tips": [
                ("🎫", "Tickets / transport", ["Buy tickets via app or machines when possible.", "Validate if required; fines can happen."], "Transit"),
                ("🕰️", "Best times to visit", ["Early mornings: less crowds in Old Town.", "Central Market: better earlier in the day."], "Timing"),
                ("🧾", "Paying", ["Cards accepted most places.", "Keep a small amount of cash for markets."], "Money"),
                ("🗣️", "Language", ["Latvian is official; English usually works in center.", "A simple “Paldies” (thanks) goes far."], "Local"),
                ("🌦️", "Weather", ["Layering is the Riga cheat code.", "Wind can be stronger near the river."], "Clothes"),
            ],
        }

        self.cards = []
        self.render()

        # live filter typing
        self.search.bind("<KeyRelease>", lambda _e: self.render())

    def clear_search(self):
        self.search.delete(0, "end")
        self.render()

    def set_tab(self, name: str):
        self.active.set(name)
        for n, b in self.tab_btns.items():
            if n == name:
                b.configure(fg_color=BRAND, hover_color=BRAND_2, text_color="white", border_color=BRAND)
            else:
                b.configure(fg_color=SURFACE_2, hover_color="#E8EEF8", text_color=TEXT, border_color=BORDER)
        self.render()

    def render(self):
        # clear
        for c in self.cards:
            try:
                c.destroy()
            except Exception:
                pass
        self.cards = []

        tab = self.active.get()
        q = (self.search.get() or "").strip().lower()

        items = self.items.get(tab, [])
        shown = 0

        for icon, title, lines, badge in items:
            hay = (title + " " + " ".join(lines) + " " + (badge or "")).lower()
            if q and (q not in hay):
                continue
            self.cards.append(make_info_card(self.scroll, icon, title, lines, badge))
            shown += 1

        if shown == 0:
            empty = ctk.CTkFrame(self.scroll, fg_color=SURFACE_2, corner_radius=20, border_width=1, border_color=BORDER)
            empty.pack(fill="x", pady=10)
            ctk.CTkLabel(empty, text="No matches. Try another search term.", font=(FONT, 13, "bold"), text_color=MUTED).pack(padx=16, pady=16)
            self.cards.append(empty)


class AIAssistantPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        TopBar(self, app, "AI Assistant", "Tap a question — or type one")

        content = GlassCard(self, radius=24, fg_color=SURFACE)
        content.pack(fill="both", expand=True, padx=22, pady=(10, 18))

        pad = ctk.CTkFrame(content, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=18)

        self.chat_area = ctk.CTkScrollableFrame(pad, fg_color="transparent", corner_radius=0)
        self.chat_area.pack(fill="both", expand=True)

        self._add_assistant("Hi! Tap a question below — or type your own. (Typed questions use a simple built-in rule set.)")

        # input row
        inp = ctk.CTkFrame(pad, fg_color="transparent")
        inp.pack(fill="x", pady=(10, 0))

        self.entry = ctk.CTkEntry(inp, placeholder_text="Ask something…", height=44, corner_radius=16)
        self.entry.pack(side="left", fill="x", expand=True)
        app.register_gesture_button(self.entry)

        send = ctk.CTkButton(
            inp,
            text="Send",
            width=140,
            height=44,
            corner_radius=16,
            fg_color=BRAND,
            hover_color=BRAND_2,
            text_color="white",
            font=(FONT, 13, "bold"),
            command=self._send_typed,
        )
        send.pack(side="left", padx=(10, 0))
        app.register_gesture_button(send)

        chips_row = ctk.CTkFrame(pad, fg_color="transparent")
        chips_row.pack(fill="x", pady=(10, 0))

        self.qa = {
            "How do I get to Old Town?": "From Central Market, take Tram 1/2 toward the center and walk ~8–12 minutes into Old Town.",
            "Next bus to airport?": "Common route: Bus 22 goes to Riga Airport (RIX). Check stops for direction + schedule.",
            "Traditional Latvian food?": "Try grey peas with bacon, rye bread, beet soup, smoked fish, and dumplings (pelmeņi).",
            "Emergency numbers?": "112 (general emergencies), 113 (ambulance), 110 (police).",
            "Best photo spot?": "Alberta iela (Art Nouveau) + Old Town streets at sunset.",
            "Where to eat cheap?": "Central Market snacks + LIDO-style cafeterias are usually budget-friendly.",
        }

        for q in self.qa.keys():
            chip = Chip(chips_row, q, command=lambda qq=q: self._ask(qq))
            chip.pack(side="left", padx=8, pady=6)
            app.register_gesture_button(chip)

    def _add_user(self, text):
        row = ctk.CTkFrame(self.chat_area, fg_color="transparent")
        row.pack(fill="x", pady=8)
        Bubble(row, text, is_user=True).pack(anchor="e", padx=8)

    def _add_assistant(self, text):
        row = ctk.CTkFrame(self.chat_area, fg_color="transparent")
        row.pack(fill="x", pady=8)
        Bubble(row, text, is_user=False).pack(anchor="w", padx=8)

    def _scroll_bottom(self):
        try:
            self.after(50, lambda: self.chat_area._parent_canvas.yview_moveto(1.0))
        except Exception:
            pass

    def _ask(self, question):
        self._add_user(question)
        self._add_assistant(self.qa.get(question, "Not preloaded yet."))
        self._scroll_bottom()

    def _send_typed(self):
        q = (self.entry.get() or "").strip()
        if not q:
            return
        self.entry.delete(0, "end")
        self._add_user(q)

        # basic “rule set” responses
        low = q.lower()
        if "emergency" in low or "112" in low or "police" in low:
            a = "Emergency: 112. Ambulance: 113. Police: 110. Tourist Police: +371 67181818."
        elif "food" in low or "eat" in low or "restaurant" in low:
            a = "Try: Riga Central Market for snacks, Folkklubs Ala Pagrabs for vibe, LIDO for budget, Rozengrāls for medieval experience."
        elif "old town" in low or "vecrīga" in low:
            a = "Old Town is best explored on foot. Start at Freedom Monument, walk into Vecrīga, then end by the river for sunset."
        elif "airport" in low:
            a = "Riga Airport (RIX): commonly Bus 22 is used. Check direction + stop boards for the latest times."
        else:
            a = "I can answer best with the preset topics right now: food, attractions, safety, transport. Try asking with those keywords 🙂"

        self._add_assistant(a)
        self._scroll_bottom()


# ---------------- MAIN APP ----------------
class CityFlowApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("LG City Flow")
        self.geometry(f"{WIDTH}x{HEIGHT}")
        self.resizable(False, False)

        # ---- gesture ----
        self.gesture = GestureDetector(
            model_path="hand_landmarker.task",
            min_hand_detection_conf=0.6,
            min_hand_presence_conf=0.6,
            min_tracking_conf=0.6,
        )

        self.gesture_enabled = True

        # smoother cursor (EMA)
        self.smooth_alpha = 0.24
        self.sx = None
        self.sy = None

        # click thresholds
        self.pinch_start_thresh = 0.50
        self.pinch_release_thresh = 0.62
        self.pinch_state = False

        self.last_click_time = 0.0
        self.click_cooldown_s = 0.30

        self._gesture_buttons = []

        # hover tracking (UI only)
        self._hover_btn = None
        self._hover_prev_border = None
        self._hover_prev_border_w = None

        # nav history
        self._history = []

        # ---- live transit client ----
        self.live = RigaLiveClient()
        self.live.start()

        # container/pages
        self.container = ctk.CTkFrame(self, fg_color=BG)
        self.container.pack(fill="both", expand=True)

        self.frames = {}
        for page in (HomePage, BusRoutesPage, TripPlannerPage, TouristInfoPage, AIAssistantPage):
            frame = page(self.container, self)
            self.frames[page] = frame
            frame.place(relwidth=1, relheight=1)

        self.current_page = HomePage
        self.show(HomePage, push_history=False)

        # --- cooler gesture cursor dot (cyan ring) ---
        self.cursor_dot = ctk.CTkLabel(
            self,
            text="◉",
            text_color=ACCENT,
            fg_color="transparent",
            font=(FONT, 26, "bold"),
            width=28,
            height=28,
        )
        self.cursor_dot.place(x=-100, y=-100)

        # camera preview
        self.preview = ctk.CTkLabel(self, text="", fg_color="#0B1220", width=240, height=135)
        self.preview.place(x=WIDTH - 260, y=HEIGHT - 170)

        self.preview_img = ctk.CTkImage(light_image=Image.new("RGB", (240, 135)), size=(240, 135))
        self.preview.configure(image=self.preview_img)

        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # loops
        self.after(10, self.gesture_loop)
        self.after(300, self.live_ui_loop)

    # --- gesture button system ---
    def register_gesture_button(self, btn):
        if btn not in self._gesture_buttons:
            self._gesture_buttons.append(btn)

    def toggle_gesture(self):
        self.gesture_enabled = not self.gesture_enabled
        try:
            home = self.frames.get(HomePage)
            if home and hasattr(home, "hero"):
                home.hero.refresh()
        except Exception:
            pass

    # --- navigation ---
    def show(self, page, push_history=True):
        if push_history and self.current_page != page:
            self._history.append(self.current_page)
        self.current_page = page
        self.frames[page].tkraise()
        self.after(40, self.update_idletasks)

    def go_back(self):
        if self._history:
            prev = self._history.pop()
            self.show(prev, push_history=False)
        else:
            self.show(HomePage, push_history=False)

    def on_close(self):
        try:
            self.live.stop()
        except Exception:
            pass
        self.gesture.release()
        self.destroy()

    # --- hover helpers (UI only) ---
    def _find_invokable(self, widget):
        w = widget
        for _ in range(30):
            if w is None:
                return None
            if isinstance(w, ctk.CTkButton):
                return w
            if hasattr(w, "invoke"):
                return w
            w = getattr(w, "master", None)
        return None

    def _apply_hover(self, btn):
        if btn is self._hover_btn:
            return

        self._clear_hover()

        if btn is None or not isinstance(btn, ctk.CTkButton):
            return

        try:
            self._hover_prev_border = btn.cget("border_color")
            self._hover_prev_border_w = btn.cget("border_width")
        except Exception:
            self._hover_prev_border = None
            self._hover_prev_border_w = None

        self._hover_btn = btn

        try:
            btn.configure(border_width=max(int(btn.cget("border_width") or 1), 2), border_color=ACCENT_2)
        except Exception:
            pass

    def _clear_hover(self):
        if self._hover_btn is None:
            return
        btn = self._hover_btn
        prev_c = self._hover_prev_border
        prev_w = self._hover_prev_border_w
        self._hover_btn = None
        self._hover_prev_border = None
        self._hover_prev_border_w = None

        if not btn.winfo_exists():
            return
        try:
            if prev_w is not None:
                btn.configure(border_width=prev_w)
            btn.configure(border_color=(prev_c if prev_c is not None else BORDER))
        except Exception:
            pass

    # --- live UI refresh loop ---
    def live_ui_loop(self):
        try:
            snapshot = self.live.get_snapshot()
            ok, status = self.live.get_status()

            bus_page = self.frames.get(BusRoutesPage)
            if bus_page and hasattr(bus_page, "set_live_stats"):
                bus_page.set_live_stats(snapshot, ok=ok, status=status)
        except Exception:
            pass
        self.after(800, self.live_ui_loop)

    # --- gesture loop ---
    def gesture_loop(self):
        frame, cursor_norm, overlap_ratio, presence = self.gesture.get_hand()

        if frame is not None:
            self.update_preview(frame)

        self.update_idletasks()

        if self.gesture_enabled and presence and cursor_norm:
            raw_x = max(0.0, min(1.0, cursor_norm[0]))
            raw_y = max(0.0, min(1.0, cursor_norm[1]))

            if self.sx is None:
                self.sx, self.sy = raw_x, raw_y
            else:
                a = self.smooth_alpha
                self.sx = (1 - a) * self.sx + a * raw_x
                self.sy = (1 - a) * self.sy + a * raw_y

            cw = max(1, self.container.winfo_width())
            ch = max(1, self.container.winfo_height())

            local_x = int(self.sx * (cw - 1))
            local_y = int(self.sy * (ch - 1))

            cont_x = self.container.winfo_x()
            cont_y = self.container.winfo_y()

            win_x = cont_x + local_x
            win_y = cont_y + local_y

            self.cursor_dot.place(x=win_x, y=win_y)

            # hover
            screen_x = self.winfo_rootx() + int(win_x)
            screen_y = self.winfo_rooty() + int(win_y)

            self.cursor_dot.place_forget()
            self.preview.place_forget()
            try:
                w = self.winfo_containing(screen_x, screen_y)
                btn = self._find_invokable(w)
                self._apply_hover(btn if isinstance(btn, ctk.CTkButton) else None)
            finally:
                self.preview.place(x=WIDTH - 260, y=HEIGHT - 170)
                self.cursor_dot.place(x=win_x, y=win_y)

            # click
            if overlap_ratio is not None:
                if (not self.pinch_state) and (overlap_ratio < self.pinch_start_thresh):
                    now = time.time()
                    if (now - self.last_click_time) > self.click_cooldown_s:
                        self.last_click_time = now

                        self.cursor_dot.configure(text_color="#FFFFFF")
                        self.after(90, lambda: self.cursor_dot.configure(text_color=ACCENT))

                        self.invoke_widget_at(win_x, win_y)

                    self.pinch_state = True
                elif self.pinch_state and (overlap_ratio > self.pinch_release_thresh):
                    self.pinch_state = False
        else:
            self.cursor_dot.place(x=-100, y=-100)
            self.sx = None
            self.sy = None
            self.pinch_state = False
            self._clear_hover()

        self.after(20, self.gesture_loop)

    def invoke_widget_at(self, win_local_x, win_local_y):
        self.update_idletasks()

        screen_x = self.winfo_rootx() + int(win_local_x)
        screen_y = self.winfo_rooty() + int(win_local_y)

        self.cursor_dot.place_forget()
        self.preview.place_forget()

        HITBOX_PAD = 2
        MIN_SIZE = 18

        try:
            w = self.winfo_containing(screen_x, screen_y)
            inv = self._find_invokable(w)
            if inv is not None:
                try:
                    inv.invoke()
                except Exception:
                    pass
                return

            for btn in list(self._gesture_buttons):
                try:
                    if not btn.winfo_exists():
                        self._gesture_buttons.remove(btn)
                        continue

                    bw = btn.winfo_width()
                    bh = btn.winfo_height()
                    if bw < MIN_SIZE or bh < MIN_SIZE:
                        continue

                    bx1 = btn.winfo_rootx() - HITBOX_PAD
                    by1 = btn.winfo_rooty() - HITBOX_PAD
                    bx2 = bx1 + bw + HITBOX_PAD * 2
                    by2 = by1 + bh + HITBOX_PAD * 2

                    if bx1 <= screen_x <= bx2 and by1 <= screen_y <= by2:
                        btn.invoke()
                        return
                except Exception:
                    pass
        finally:
            self.preview.place(x=WIDTH - 260, y=HEIGHT - 170)
            self.cursor_dot.place(x=win_local_x, y=win_local_y)

    def update_preview(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((240, 135))
        self.preview_img.configure(light_image=img, dark_image=img)
        self.preview.configure(image=self.preview_img)


# ---------------- RUN ----------------
if __name__ == "__main__":
    app = CityFlowApp()
    app.mainloop()
