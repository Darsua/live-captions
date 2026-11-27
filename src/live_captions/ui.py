"""Native GNOME (Libadwaita / GTK4) bilingual live captioning window with workspace sessions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import queue
import re
import threading
import time
import fugashi
from jamdict import Jamdict
import gi

gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gio", "2.0")
gi.require_version("GObject", "2.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk, Pango

from live_captions.audio import AudioCapture
from live_captions.sessions import (
    SessionStore,
    SessionSummary,
    TranscriptEntry,
    list_sessions,
    load_workspace,
    save_workspace,
)
from live_captions.transcriber import BilingualTranscriber, CaptionResult, VramMonitor

MAX_HISTORY_ITEMS = 200
_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf々]")
_TAGGER = fugashi.Tagger()
_JMDICT: Jamdict | None = None

APP_CSS = """
.caption-card {
    padding: 10px 14px;
    margin: 0 12px;
}
.caption-card-live {
    border: 1px solid alpha(@accent_color, 0.55);
    border-left: 3px solid @accent_color;
}
.lang-badge {
    color: @accent_color;
    font-size: 10px;
    font-weight: 700;
    padding-top: 5px;
}
.furi-reading {
    color: alpha(@accent_color, 0.92);
    font-size: 8.5px;
    font-weight: 500;
    letter-spacing: -0.2px;
    margin: 0;
    padding: 0;
}
.orig-text {
    font-size: 15px;
    font-weight: 600;
}
.tok-particle {
    color: #f6d32d;
    margin-left: 1px;
    margin-right: 5px;
}
.tok-aux {
    color: alpha(@window_fg_color, 0.78);
}
.trans-text {
    color: #9be3b8;
    font-size: 15px;
    font-weight: 600;
}
.ruby-token {
    border-radius: 5px;
    padding: 0 2px;
    transition: background-color 120ms ease;
}
.ruby-token:hover {
    background-color: alpha(@accent_color, 0.28);
}
.card-delete-btn {
    opacity: 0;
    min-height: 24px;
    min-width: 24px;
    padding: 2px;
    transition: opacity 120ms ease;
}
.caption-card:hover .card-delete-btn {
    opacity: 0.65;
}
.caption-card .card-delete-btn:hover {
    opacity: 1.0;
    color: @error_color;
}
.recording-active {
    color: @error_color;
}
.sidebar-rec-dot {
    color: @error_color;
    font-size: 11px;
    font-weight: 700;
}
.sidebar-row-btn {
    min-height: 24px;
    min-width: 24px;
    padding: 2px;
    opacity: 0.7;
}
.sidebar-row-btn:hover {
    opacity: 1.0;
}
.dim-caption {
    color: alpha(@window_fg_color, 0.58);
    font-size: 11.5px;
}
.sidebar-empty-box {
    padding: 20px 16px;
}
.dict-tooltip {
    padding: 2px 4px;
}
.dict-head {
    color: #78aeed;
    font-size: 13.5px;
    font-weight: 700;
}
.dict-pos {
    color: #f6d32d;
    font-size: 11px;
    font-weight: 600;
}
.dict-gloss {
    color: alpha(@window_fg_color, 0.92);
    font-size: 12.5px;
}
.placeholder-text {
    color: alpha(@window_fg_color, 0.65);
    font-size: 14px;
    padding: 16px;
}
"""

LANG_OPTIONS = [
    ("auto", "Auto"),
    ("ja", "Japanese"),
    ("id", "Indonesian"),
    ("en", "English"),
]


def _kata_to_hira(text: str) -> str:
    return "".join(
        chr(ord(ch) - 0x60) if "\u30a1" <= ch <= "\u30f6" else ch for ch in text
    )


def _get_jmdict() -> Jamdict:
    global _JMDICT
    if _JMDICT is None:
        _JMDICT = Jamdict()
    return _JMDICT


@lru_cache(maxsize=2048)
def lookup_word_parts(surface: str, kana: str, pos1: str, lemma: str) -> tuple[str, str, tuple[str, ...]]:
    """Return (header, pos, glosses) from offline JMdict for a Japanese token."""
    query = lemma.split("-")[0] if lemma and lemma != "*" else surface
    jmd = _get_jmdict()
    res = jmd.lookup(query)
    glosses: list[str] = []
    if res.entries:
        has_kanji = bool(_KANJI_RE.search(query))
        if has_kanji:
            candidates = [
                e for e in res.entries if any(k.text == query for k in e.kanji_forms)
            ] or res.entries
        else:
            candidates = [e for e in res.entries if not e.kanji_forms] or res.entries

        for entry in candidates[:4]:
            for sense in entry.senses:
                pos_tags = " ".join(sense.pos).lower()
                if pos1 == "助詞" and "particle" not in pos_tags and "prt" not in pos_tags:
                    continue
                if pos1 == "助動詞" and "noun" in pos_tags and "auxiliary" not in pos_tags and "expressions" not in pos_tags:
                    continue
                text = "; ".join(g.text for g in sense.gloss[:3] if g.text)
                if text and text not in glosses:
                    glosses.append(text)
                if len(glosses) >= 3:
                    break
            if len(glosses) >= 3:
                break
        if not glosses:
            for sense in candidates[0].senses[:2]:
                text = "; ".join(g.text for g in sense.gloss[:3] if g.text)
                if text:
                    glosses.append(text)

    header = query if not kana or kana == query else f"{query} ({kana})"
    return header, pos1, tuple(glosses)


def tokenize_furigana(text: str) -> list[tuple[str, str | None, str, str, str]]:
    """Tokenize Japanese text into (surface, furigana, pos1, lemma, kana) tuples."""
    tokens: list[tuple[str, str | None, str, str, str]] = []
    for word in _TAGGER(text):
        surface = word.surface
        if not surface:
            continue
        pos1 = getattr(word.feature, "pos1", "") or ""
        lemma = getattr(word.feature, "lemma", None) or surface
        kana = getattr(word.feature, "kana", None) or getattr(word.feature, "pron", None) or ""
        hira_full = _kata_to_hira(kana) if kana and kana != "*" else ""

        if not _KANJI_RE.search(surface) or not hira_full:
            tokens.append((surface, None, pos1, lemma, hira_full))
            continue

        hira = hira_full
        suffix = ""
        base = surface
        while base and hira and base[-1] == hira[-1] and not _KANJI_RE.search(base[-1]):
            suffix = base[-1] + suffix
            base = base[:-1]
            hira = hira[:-1]

        if base and _KANJI_RE.search(base) and hira and base != hira:
            tokens.append((base, hira, pos1, lemma, hira_full))
        elif base:
            tokens.append((base, None, pos1, lemma, hira_full))
        if suffix:
            tokens.append((suffix, None, pos1, lemma, hira_full))

    merged: list[tuple[str, str | None, str, str, str]] = []
    for tok in tokens:
        surf, read, pos1, lemma, hira = tok
        if merged:
            prev_s, prev_r, prev_p, _prev_l, prev_h = merged[-1]
            # Merge compound particles (e.g. には, では, のに, ても) and の+で (ので).
            is_node = prev_s == "の" and prev_p == "助詞" and surf == "で" and pos1 == "助動詞"
            is_two_particles = (
                prev_p == "助詞"
                and pos1 == "助詞"
                and prev_r is None
                and read is None
                and not _KANJI_RE.search(prev_s + surf)
            )
            if is_node or is_two_particles:
                comb = prev_s + surf
                merged[-1] = (comb, None, "助詞", comb, (prev_h + hira) or comb)
                continue
        merged.append(tok)

    return merged


def _on_token_tooltip(
    _widget: Gtk.Widget, _x: int, _y: int, _kb: bool, tooltip: Gtk.Tooltip, meta: tuple[str, str, str, str]
) -> bool:
    header, pos, glosses = lookup_word_parts(*meta)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    box.add_css_class("dict-tooltip")

    top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    head_lbl = Gtk.Label(label=header)
    head_lbl.add_css_class("dict-head")
    head_lbl.set_xalign(0.0)
    top.append(head_lbl)

    if pos:
        pos_lbl = Gtk.Label(label=pos)
        pos_lbl.add_css_class("dict-pos")
        pos_lbl.set_valign(Gtk.Align.CENTER)
        top.append(pos_lbl)
    box.append(top)

    for g in glosses:
        g_lbl = Gtk.Label(label=f"• {g}")
        g_lbl.add_css_class("dict-gloss")
        g_lbl.set_xalign(0.0)
        g_lbl.set_wrap(True)
        g_lbl.set_max_width_chars(42)
        box.append(g_lbl)

    tooltip.set_custom(box)
    return True


def _make_ruby_token_box(token: tuple[str, str | None, str, str, str]) -> Gtk.Box:
    surface, reading, pos1, lemma, hira_full = token
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    box.set_valign(Gtk.Align.END)

    if reading:
        rt = Gtk.Label(label=reading)
        rt.add_css_class("furi-reading")
        rt.set_halign(Gtk.Align.CENTER)
        box.append(rt)

    base = Gtk.Label(label=surface)
    base.add_css_class("orig-text")
    if pos1 == "助詞":
        base.add_css_class("tok-particle")
    elif pos1 == "助動詞":
        base.add_css_class("tok-aux")
    base.set_halign(Gtk.Align.CENTER)
    base.set_valign(Gtk.Align.END)
    box.append(base)

    if pos1 not in ("補助記号", "空白"):
        box.add_css_class("ruby-token")
        box.set_has_tooltip(True)
        box.connect("query-tooltip", _on_token_tooltip, (surface, hira_full, pos1, lemma))

    return box


class CaptionCard(Gtk.Box):
    """Native Libadwaita card showing equal-weight original (+ furigana), translation, and hover delete."""

    def __init__(
        self,
        result: CaptionResult,
        entry_id: str | None = None,
        on_delete=None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.add_css_class("card")
        self.add_css_class("caption-card")
        self.entry_id = entry_id
        self._on_delete = on_delete
        self._is_final = result.is_final
        self._last_orig: tuple[str, str] | None = None
        self._trans_lbl: Gtk.Label | None = None
        self._del_btn: Gtk.Button | None = None
        self._wrap_box: Adw.WrapBox | None = None
        self._ruby_tokens: list[tuple[str, str | None, str, str, str]] = []
        self._ruby_boxes: list[Gtk.Box] = []
        self.update(result)

    def set_entry(self, entry_id: str | None, on_delete=None) -> None:
        self.entry_id = entry_id
        if on_delete is not None:
            self._on_delete = on_delete
        if self._del_btn is not None:
            self._del_btn.set_visible(bool(self._is_final and self._on_delete is not None))

    def _handle_delete(self, _btn: Gtk.Button) -> None:
        if self._on_delete is not None:
            self._on_delete(self)

    def _update_ruby_incremental(self, text: str) -> bool:
        if self._wrap_box is None:
            return False
        new_tokens = tokenize_furigana(text)
        prefix = 0
        limit = min(len(self._ruby_tokens), len(new_tokens))
        while prefix < limit and self._ruby_tokens[prefix] == new_tokens[prefix]:
            prefix += 1
        while len(self._ruby_boxes) > prefix:
            old_box = self._ruby_boxes.pop()
            self._wrap_box.remove(old_box)
        for token in new_tokens[prefix:]:
            box = _make_ruby_token_box(token)
            self._wrap_box.append(box)
            self._ruby_boxes.append(box)
        self._ruby_tokens = new_tokens
        return True

    def update(self, result: CaptionResult) -> None:
        self._is_final = result.is_final
        if result.is_final:
            self.remove_css_class("caption-card-live")
        else:
            self.add_css_class("caption-card-live")

        if self._del_btn is not None:
            self._del_btn.set_visible(bool(result.is_final and self._on_delete is not None))

        orig_key = (result.language, result.original)
        if orig_key == self._last_orig:
            if self._trans_lbl is not None:
                self._trans_lbl.set_text(result.translation or result.original)
            return

        if (
            self._last_orig is not None
            and self._last_orig[0] == "ja"
            and result.language == "ja"
            and self._update_ruby_incremental(result.original)
        ):
            self._last_orig = orig_key
            if self._trans_lbl is not None:
                self._trans_lbl.set_text(result.translation or result.original)
            return

        self._last_orig = orig_key

        while (child := self.get_first_child()) is not None:
            self.remove(child)
        self._trans_lbl = None
        self._del_btn = None
        self._wrap_box = None
        self._ruby_tokens = []
        self._ruby_boxes = []

        orig_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        badge = Gtk.Label(label=f"[{result.language}]")
        badge.add_css_class("lang-badge")
        badge.set_valign(Gtk.Align.START)
        orig_row.append(badge)

        if result.language == "ja":
            wrap = Adw.WrapBox()
            wrap.set_child_spacing(0)
            wrap.set_line_spacing(4)
            wrap.set_valign(Gtk.Align.START)
            wrap.set_hexpand(True)
            self._wrap_box = wrap
            self._update_ruby_incremental(result.original)
            orig_row.append(wrap)
        else:
            lbl = Gtk.Label(label=result.original)
            lbl.set_wrap(True)
            lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            lbl.set_xalign(0.0)
            lbl.set_hexpand(True)
            lbl.add_css_class("orig-text")
            orig_row.append(lbl)

        del_btn = Gtk.Button(icon_name="user-trash-symbolic")
        del_btn.add_css_class("flat")
        del_btn.add_css_class("card-delete-btn")
        del_btn.set_valign(Gtk.Align.START)
        del_btn.set_tooltip_text("Delete line")
        del_btn.connect("clicked", self._handle_delete)
        del_btn.set_visible(bool(result.is_final and self._on_delete is not None))
        self._del_btn = del_btn
        orig_row.append(del_btn)
        self.append(orig_row)

        if result.language != "en":
            trans_lbl = Gtk.Label(label=result.translation or result.original)
            trans_lbl.set_wrap(True)
            trans_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            trans_lbl.set_xalign(0.0)
            trans_lbl.set_hexpand(True)
            trans_lbl.add_css_class("trans-text")
            self._trans_lbl = trans_lbl
            self.append(trans_lbl)


class _SessionRow(Gtk.ListBoxRow):
    """Sidebar row representing a saved JSONL session."""

    def __init__(
        self,
        summary: SessionSummary,
        is_recording: bool,
        on_rename,
        on_delete,
    ) -> None:
        super().__init__()
        self.summary = summary
        self.count_lbl = Gtk.Label()

        outer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        outer.set_margin_top(6)
        outer.set_margin_bottom(6)
        outer.set_margin_start(6)
        outer.set_margin_end(4)

        meta = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        meta.set_hexpand(True)

        title_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        title_lbl = Gtk.Label(label=summary.title)
        title_lbl.set_xalign(0.0)
        title_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        title_lbl.set_hexpand(True)
        title_row.append(title_lbl)

        if is_recording:
            rec_lbl = Gtk.Label(label="● REC")
            rec_lbl.add_css_class("sidebar-rec-dot")
            title_row.append(rec_lbl)

        self.count_lbl.set_xalign(0.0)
        self.count_lbl.add_css_class("dim-caption")
        self.set_line_count(summary.line_count)

        meta.append(title_row)
        meta.append(self.count_lbl)
        outer.append(meta)

        rename_btn = Gtk.Button(icon_name="document-edit-symbolic")
        rename_btn.add_css_class("flat")
        rename_btn.add_css_class("sidebar-row-btn")
        rename_btn.set_valign(Gtk.Align.CENTER)
        rename_btn.set_tooltip_text("Rename session")
        rename_btn.connect("clicked", lambda _b: on_rename(summary.path))
        outer.append(rename_btn)

        del_btn = Gtk.Button(icon_name="user-trash-symbolic")
        del_btn.add_css_class("flat")
        del_btn.add_css_class("sidebar-row-btn")
        del_btn.set_valign(Gtk.Align.CENTER)
        del_btn.set_tooltip_text("Delete session")
        del_btn.connect("clicked", lambda _b: on_delete(summary.path))
        outer.append(del_btn)

        self.set_child(outer)

    def set_line_count(self, count: int) -> None:
        self.summary.line_count = count
        noun = "line" if count == 1 else "lines"
        self.count_lbl.set_text(f"{count} {noun}")


class SubtitleWindow(Adw.ApplicationWindow):
    """Native GNOME Libadwaita dual-model subtitle window with workspace sessions."""

    def __init__(
        self,
        app: Adw.Application,
        source: str,
        language: str,
        device: str,
        compute_type: str,
        rms_threshold: float,
        mcp_status_fn: object | None = None,
    ) -> None:
        super().__init__(application=app, title="Live Captions")
        self.source = source
        self.source_language = language
        self.device = device
        self.compute_type = compute_type
        self.rms_threshold = rms_threshold
        self._mcp_status_fn = mcp_status_fn

        self.capture: AudioCapture | None = None
        self._stop_worker = threading.Event()
        self._reset_partial = threading.Event()
        self._refine_lock = threading.Lock()
        self._refine_queue: queue.Queue[
            tuple[CaptionCard, object, str, SessionStore | None, str | None] | None
        ] = queue.Queue(maxsize=8)

        self._mode = "ephemeral"  # "ephemeral" | "recording" | "viewing"
        self._workspace: Path | None = load_workspace()
        self._active_session: SessionStore | None = None
        self._history_cards: list[CaptionCard] = []
        self._live_card: CaptionCard | None = None
        self._session_rows: dict[Path, _SessionRow] = {}

        self._model_ready = False
        self._init_error: str | None = None
        self._last_latency_ms: int | None = None
        self._inflight_refine = 0
        self._vram = VramMonitor()

        self.set_default_size(960, 360)

        self.split_view = Adw.OverlaySplitView()
        self.split_view.set_collapsed(True)
        self.split_view.set_show_sidebar(False)
        self.split_view.set_min_sidebar_width(250)
        self.split_view.set_max_sidebar_width(290)

        self.split_view.set_sidebar(self._build_sidebar())
        self.split_view.set_content(self._build_main_content())
        self.set_content(self.split_view)

        self._refresh_sidebar()
        self._update_mode_ui()
        self._status_timer_id = GLib.timeout_add_seconds(3, self._on_status_tick)

        self.connect("close-request", self._on_close)
        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _build_sidebar(self) -> Gtk.Widget:
        side_view = Adw.ToolbarView()

        side_header = Adw.HeaderBar()
        side_header.set_show_start_title_buttons(False)
        side_header.set_show_end_title_buttons(False)

        self.sidebar_title = Adw.WindowTitle(title="Transcripts", subtitle="No folder selected")
        side_header.set_title_widget(self.sidebar_title)

        open_btn = Gtk.Button(icon_name="folder-open-symbolic")
        open_btn.set_tooltip_text("Open Workspace Folder…")
        open_btn.connect("clicked", lambda _b: self._choose_workspace(after=None))
        side_header.pack_start(open_btn)

        new_btn = Gtk.Button(icon_name="list-add-symbolic")
        new_btn.set_tooltip_text("New Recorded Session")
        new_btn.connect("clicked", self._on_new_session_clicked)
        side_header.pack_end(new_btn)

        side_view.add_top_bar(side_header)

        side_body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        self.live_list = Gtk.ListBox()
        self.live_list.add_css_class("navigation-sidebar")
        self.live_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.live_list.set_activate_on_single_click(True)
        self.live_list.connect("row-activated", lambda _lb, _r: self._enter_ephemeral())

        self.live_row = Gtk.ListBoxRow()
        live_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        live_box.set_margin_top(8)
        live_box.set_margin_bottom(8)
        live_box.set_margin_start(8)
        live_box.set_margin_end(8)
        mic_icon = Gtk.Image.new_from_icon_name("audio-input-microphone-symbolic")
        live_box.append(mic_icon)
        live_labels = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        live_lbl = Gtk.Label(label="Live (Ephemeral)")
        live_lbl.set_xalign(0.0)
        live_sub = Gtk.Label(label="Not saved to disk")
        live_sub.set_xalign(0.0)
        live_sub.add_css_class("dim-caption")
        live_labels.append(live_lbl)
        live_labels.append(live_sub)
        live_box.append(live_labels)
        self.live_row.set_child(live_box)
        self.live_list.append(self.live_row)
        side_body.append(self.live_list)

        side_body.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        self.sidebar_stack = Gtk.Stack()
        self.sidebar_stack.set_vexpand(True)

        empty_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        empty_box.add_css_class("sidebar-empty-box")
        empty_box.set_valign(Gtk.Align.CENTER)
        empty_box.set_halign(Gtk.Align.CENTER)
        folder_icon = Gtk.Image.new_from_icon_name("folder-symbolic")
        folder_icon.set_pixel_size(36)
        folder_icon.add_css_class("dim-label")
        empty_box.append(folder_icon)
        empty_lbl = Gtk.Label(label="Open a workspace folder to save & resume transcripts")
        empty_lbl.set_wrap(True)
        empty_lbl.set_justify(Gtk.Justification.CENTER)
        empty_lbl.add_css_class("dim-caption")
        empty_box.append(empty_lbl)
        open_pill = Gtk.Button(label="Open Folder…")
        open_pill.add_css_class("suggested-action")
        open_pill.add_css_class("pill")
        open_pill.connect("clicked", lambda _b: self._choose_workspace(after=None))
        empty_box.append(open_pill)
        self.sidebar_stack.add_named(empty_box, "empty")

        sess_scroll = Gtk.ScrolledWindow()
        sess_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        sess_scroll.set_vexpand(True)
        sess_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)

        self.sessions_list = Gtk.ListBox()
        self.sessions_list.add_css_class("navigation-sidebar")
        self.sessions_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.sessions_list.set_activate_on_single_click(True)
        self.sessions_list.connect("row-activated", self._on_session_row_activated)
        sess_box.append(self.sessions_list)

        self.sessions_empty_lbl = Gtk.Label(label="No saved sessions yet")
        self.sessions_empty_lbl.add_css_class("placeholder-text")
        self.sessions_empty_lbl.set_halign(Gtk.Align.CENTER)
        sess_box.append(self.sessions_empty_lbl)

        sess_scroll.set_child(sess_box)
        self.sidebar_stack.add_named(sess_scroll, "list")

        side_body.append(self.sidebar_stack)
        side_view.set_content(side_body)
        return side_view

    def _build_main_content(self) -> Gtk.Widget:
        toolbar_view = Adw.ToolbarView()
        header = Adw.HeaderBar()

        self.sidebar_btn = Gtk.ToggleButton(icon_name="sidebar-show-symbolic")
        self.sidebar_btn.set_tooltip_text("Toggle transcript sessions sidebar")
        self.sidebar_btn.bind_property(
            "active",
            self.split_view,
            "show-sidebar",
            GObject.BindingFlags.BIDIRECTIONAL | GObject.BindingFlags.SYNC_CREATE,
        )
        header.pack_start(self.sidebar_btn)

        lang_names = Gtk.StringList.new([label for _, label in LANG_OPTIONS])
        self.lang_dropdown = Gtk.DropDown(model=lang_names)
        for idx, (code, _) in enumerate(LANG_OPTIONS):
            if code == self.source_language:
                self.lang_dropdown.set_selected(idx)
                break
        self.lang_dropdown.connect("notify::selected", self._on_lang_changed)
        header.pack_start(self.lang_dropdown)

        self.title_widget = Adw.WindowTitle(
            title="Live Captions",
            subtitle=self._format_status(),
        )
        header.set_title_widget(self.title_widget)

        self.pause_btn = Gtk.ToggleButton(icon_name="media-playback-pause-symbolic")
        self.pause_btn.set_tooltip_text("Pause / Resume")
        self.pause_btn.connect("toggled", self._on_pause_toggled)
        header.pack_end(self.pause_btn)

        self.clear_btn = Gtk.Button(icon_name="edit-clear-all-symbolic")
        self.clear_btn.set_tooltip_text("Clear transcript")
        self.clear_btn.connect("clicked", self._on_clear_clicked)
        header.pack_end(self.clear_btn)

        self.record_btn = Gtk.Button(icon_name="media-record-symbolic")
        self.record_btn.connect("clicked", self._on_record_clicked)
        header.pack_end(self.record_btn)

        toolbar_view.add_top_bar(header)

        self.session_banner = Adw.Banner(
            title="Viewing saved session — live audio is paused for this transcript"
        )
        self.session_banner.set_button_label("Resume Recording")
        self.session_banner.connect("button-clicked", lambda _b: self._resume_recording())
        toolbar_view.add_top_bar(self.session_banner)

        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.scrolled.set_propagate_natural_width(False)
        self.scrolled.set_vexpand(True)

        self._follow_bottom = True
        self._programmatic_scroll = False
        self._last_vadj_val: float = 0.0
        self._scroll_idle_id: int = 0
        vadj = self.scrolled.get_vadjustment()
        vadj.connect("notify::upper", self._on_vadj_upper_changed)
        vadj.connect("notify::page-size", self._on_vadj_upper_changed)
        vadj.connect("value-changed", self._on_vadj_value_changed)

        self.list_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.list_box.set_margin_top(10)
        self.list_box.set_margin_bottom(12)
        self.scrolled.set_child(self.list_box)

        self.placeholder = Gtk.Label(label="Initializing GPU speech models...")
        self.placeholder.set_xalign(0.0)
        self.placeholder.add_css_class("placeholder-text")
        self.list_box.append(self.placeholder)

        toolbar_view.set_content(self.scrolled)
        return toolbar_view

    def _format_status(self) -> str:
        if self._init_error:
            return self._init_error
        if not self._model_ready:
            state = "Loading models"
        elif self._mode == "viewing":
            state = "Viewing"
        elif self.capture is not None and self.capture.paused.is_set():
            state = "Paused"
        elif self._inflight_refine > 0:
            state = "Refining"
        elif self._mode == "recording":
            state = "Recording"
        else:
            state = "Listening"

        parts = [state]
        if (
            self._last_latency_ms is not None
            and state not in ("Paused", "Viewing", "Loading models")
        ):
            parts.append(f"{self._last_latency_ms}ms")
        vram = self._vram.used_gb()
        if vram is not None:
            parts.append(f"{vram:.1f} GB")
        if callable(self._mcp_status_fn):
            mcp_lbl = self._mcp_status_fn()
            if mcp_lbl:
                parts.append(str(mcp_lbl))
        return " · ".join(parts)

    def _refresh_status(self) -> bool:
        self.title_widget.set_subtitle(self._format_status())
        return False

    def _on_status_tick(self) -> bool:
        if self._stop_worker.is_set():
            return False
        self._refresh_status()
        return True

    def _update_mode_ui(self) -> None:
        if self._mode == "recording" and self._active_session is not None:
            self.title_widget.set_title(f"● {self._active_session.title}")
            self.record_btn.add_css_class("recording-active")
            self.record_btn.set_tooltip_text("Stop recording (switch to view mode)")
            self.clear_btn.set_visible(False)
            self.session_banner.set_revealed(False)
            self.live_list.unselect_all()
        elif self._mode == "viewing" and self._active_session is not None:
            self.title_widget.set_title(self._active_session.title)
            self.record_btn.remove_css_class("recording-active")
            self.record_btn.set_tooltip_text("Resume recording onto this session")
            self.clear_btn.set_visible(False)
            self.session_banner.set_revealed(True)
            self.live_list.unselect_all()
        else:
            self.title_widget.set_title("Live Captions")
            self.record_btn.remove_css_class("recording-active")
            self.record_btn.set_tooltip_text("Start recording a new saved session")
            self.clear_btn.set_visible(True)
            self.session_banner.set_revealed(False)
            self.live_list.select_row(self.live_row)

        if self._active_session is not None:
            row = self._session_rows.get(self._active_session.path)
            if row is not None:
                self.sessions_list.select_row(row)
        else:
            self.sessions_list.unselect_all()

        self.pause_btn.set_visible(self._mode != "viewing")
        self._refresh_status()

    def _refresh_sidebar(self) -> None:
        while (child := self.sessions_list.get_first_child()) is not None:
            self.sessions_list.remove(child)
        self._session_rows.clear()

        if self._workspace is None or not self._workspace.is_dir():
            self.sidebar_title.set_subtitle("No folder selected")
            self.sidebar_stack.set_visible_child_name("empty")
            return

        self.sidebar_title.set_subtitle(self._workspace.name)
        self.sidebar_stack.set_visible_child_name("list")
        summaries = list_sessions(self._workspace)
        self.sessions_empty_lbl.set_visible(len(summaries) == 0)

        active_path = (
            self._active_session.path
            if self._mode == "recording" and self._active_session is not None
            else None
        )
        for summary in summaries:
            row = _SessionRow(
                summary=summary,
                is_recording=(active_path == summary.path),
                on_rename=self._prompt_rename_session,
                on_delete=self._prompt_delete_session,
            )
            self.sessions_list.append(row)
            self._session_rows[summary.path] = row

        if self._active_session is not None:
            active_row = self._session_rows.get(self._active_session.path)
            if active_row is not None:
                self.sessions_list.select_row(active_row)

    def _clear_cards(self, placeholder_text: str | None) -> None:
        for card in self._history_cards:
            self.list_box.remove(card)
        self._history_cards.clear()
        if self._live_card is not None:
            self.list_box.remove(self._live_card)
            self._live_card = None
        if placeholder_text is not None:
            self.placeholder.set_text(placeholder_text)
            self.placeholder.set_visible(True)
        else:
            self.placeholder.set_visible(False)
        self._follow_bottom = True
        self._last_vadj_val = 0.0

    def _drain_capture_queue(self) -> None:
        self._reset_partial.set()
        if self.capture is not None:
            while not self.capture.queue.empty():
                try:
                    self.capture.queue.get_nowait()
                except Exception:
                    break

    def _enter_ephemeral(self) -> None:
        self.split_view.set_show_sidebar(False)
        if self._mode == "ephemeral" and self._active_session is None:
            return
        self._active_session = None
        self._mode = "ephemeral"
        self._clear_cards("Listening..." if self._model_ready else "Initializing GPU speech models...")
        self._drain_capture_queue()
        self._refresh_sidebar()
        self._update_mode_ui()

    def _start_new_session(self) -> None:
        if self._workspace is None:
            self._choose_workspace(after="new_session")
            return
        if self.pause_btn.get_active():
            self.pause_btn.set_active(False)
        store = SessionStore.create(self._workspace)
        self._active_session = store
        self._mode = "recording"
        self._clear_cards("Recording new session — waiting for speech...")
        self._drain_capture_queue()
        self._refresh_sidebar()
        self._update_mode_ui()
        self.split_view.set_show_sidebar(False)

    def _open_session(self, path: Path) -> None:
        self.split_view.set_show_sidebar(False)
        if (
            self._active_session is not None
            and self._active_session.path == path
            and self._mode == "recording"
        ):
            return
        try:
            store = SessionStore.load(path)
        except OSError as exc:
            self.title_widget.set_subtitle(f"Failed to load session: {exc}")
            return

        self._active_session = store
        self._mode = "viewing"
        self._clear_cards("No lines in this session yet." if not store.entries else None)
        for entry in store.entries:
            res = CaptionResult(
                language=entry.language,
                original=entry.original,
                translation=entry.translation,
                is_final=True,
            )
            card = CaptionCard(res, entry_id=entry.id, on_delete=self._on_delete_card)
            self._history_cards.append(card)
            self.list_box.append(card)
        self._refresh_sidebar()
        self._update_mode_ui()
        self._schedule_scroll()

    def _resume_recording(self) -> None:
        if self._active_session is None:
            self._start_new_session()
            return
        if self.pause_btn.get_active():
            self.pause_btn.set_active(False)
        self._mode = "recording"
        self._drain_capture_queue()
        if not self._history_cards and self._live_card is None:
            self.placeholder.set_text("Recording — waiting for speech...")
            self.placeholder.set_visible(True)
        self._refresh_sidebar()
        self._update_mode_ui()

    def _on_new_session_clicked(self, _btn: Gtk.Button) -> None:
        self._start_new_session()

    def _on_record_clicked(self, _btn: Gtk.Button) -> None:
        if self._mode == "ephemeral":
            self._start_new_session()
        elif self._mode == "viewing":
            self._resume_recording()
        elif self._mode == "recording":
            self._mode = "viewing"
            self._live_card = self._finalize_discard_live(self._live_card)
            self._refresh_sidebar()
            self._update_mode_ui()

    def _finalize_discard_live(self, card: CaptionCard | None) -> None:
        if card is not None:
            self.list_box.remove(card)
        return None

    def _on_session_row_activated(self, _listbox: Gtk.ListBox, row: Gtk.ListBoxRow) -> None:
        if isinstance(row, _SessionRow):
            self._open_session(row.summary.path)

    def _choose_workspace(self, after: str | None) -> None:
        dialog = Gtk.FileDialog.new()
        dialog.set_title("Open Transcript Workspace Folder")
        if self._workspace is not None and self._workspace.is_dir():
            dialog.set_initial_folder(Gio.File.new_for_path(str(self._workspace)))

        def _on_done(dlg: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
            try:
                gfile = dlg.select_folder_finish(res)
            except GLib.Error:
                return
            if gfile is None:
                return
            raw = gfile.get_path()
            if not raw:
                return
            path = Path(raw)
            if not path.is_dir():
                return
            self._workspace = path
            save_workspace(path)
            if self._mode in ("recording", "viewing"):
                self._enter_ephemeral()
            else:
                self._refresh_sidebar()
                self._update_mode_ui()
            if after == "new_session":
                self._start_new_session()

        dialog.select_folder(self, None, _on_done)

    def _prompt_rename_session(self, path: Path) -> None:
        dlg = Adw.AlertDialog.new("Rename Session", None)
        entry = Gtk.Entry(text=path.stem)
        entry.set_activates_default(True)
        dlg.set_extra_child(entry)
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("rename", "Rename")
        dlg.set_response_appearance("rename", Adw.ResponseAppearance.SUGGESTED)
        dlg.set_default_response("rename")
        dlg.set_close_response("cancel")

        def _on_chosen(d: Adw.AlertDialog, res: Gio.AsyncResult) -> None:
            try:
                choice = d.choose_finish(res)
            except GLib.Error:
                return
            if choice != "rename":
                return
            new_name = entry.get_text()
            try:
                if self._active_session is not None and self._active_session.path == path:
                    self._active_session.rename(new_name)
                else:
                    SessionStore.load(path).rename(new_name)
            except (ValueError, FileExistsError, OSError) as exc:
                self.title_widget.set_subtitle(f"Rename failed: {exc}")
                return
            self._refresh_sidebar()
            self._update_mode_ui()

        dlg.choose(self, None, _on_chosen)

    def _prompt_delete_session(self, path: Path) -> None:
        dlg = Adw.AlertDialog.new(
            "Delete Session?",
            f'Delete "{path.stem}.jsonl" permanently? This cannot be undone.',
        )
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("delete", "Delete")
        dlg.set_response_appearance("delete", Adw.ResponseAppearance.DESTRUCTIVE)
        dlg.set_default_response("cancel")
        dlg.set_close_response("cancel")

        def _on_chosen(d: Adw.AlertDialog, res: Gio.AsyncResult) -> None:
            try:
                choice = d.choose_finish(res)
            except GLib.Error:
                return
            if choice != "delete":
                return
            if self._active_session is not None and self._active_session.path == path:
                store = self._active_session
                self._enter_ephemeral()
                store.delete_file()
            else:
                path.unlink(missing_ok=True)
            self._refresh_sidebar()

        dlg.choose(self, None, _on_chosen)

    def _on_delete_card(self, card: CaptionCard) -> None:
        if card.get_parent() is not None:
            self.list_box.remove(card)
        if card in self._history_cards:
            self._history_cards.remove(card)
        if self._active_session is not None and card.entry_id is not None:
            self._active_session.delete(card.entry_id)
            row = self._session_rows.get(self._active_session.path)
            if row is not None:
                row.set_line_count(len(self._active_session.entries))
        if not self._history_cards and self._live_card is None:
            msg = (
                "No lines in this session yet."
                if self._mode == "viewing"
                else "Listening — waiting for speech..."
            )
            self.placeholder.set_text(msg)
            self.placeholder.set_visible(True)

    def _on_lang_changed(self, dropdown: Gtk.DropDown, _pspec) -> None:
        idx = dropdown.get_selected()
        if 0 <= idx < len(LANG_OPTIONS):
            self.source_language = LANG_OPTIONS[idx][0]
            self._reset_partial.set()

    def _on_pause_toggled(self, btn: Gtk.ToggleButton) -> None:
        if self.capture is None:
            return
        if btn.get_active():
            self.capture.paused.set()
            btn.set_icon_name("media-playback-start-symbolic")
        else:
            self.capture.paused.clear()
            btn.set_icon_name("media-playback-pause-symbolic")
        self._refresh_status()

    def _on_clear_clicked(self, _btn: Gtk.Button) -> None:
        if self._mode != "ephemeral":
            return
        self._clear_cards("Listening...")

    def _on_close(self, *_args) -> bool:
        self._stop_worker.set()
        if self._status_timer_id:
            GLib.source_remove(self._status_timer_id)
            self._status_timer_id = 0
        if self._scroll_idle_id:
            GLib.source_remove(self._scroll_idle_id)
            self._scroll_idle_id = 0
        try:
            self._refine_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.capture is not None:
            self.capture.stop()
        self._vram.close()
        return False

    def _schedule_scroll(self) -> None:
        if self._follow_bottom and not self._scroll_idle_id:
            self._scroll_idle_id = GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        self._scroll_idle_id = 0
        if not self._follow_bottom:
            return False
        adj = self.scrolled.get_vadjustment()
        target = max(0.0, adj.get_upper() - adj.get_page_size())
        self._programmatic_scroll = True
        adj.set_value(target)
        self._last_vadj_val = adj.get_value()
        self._programmatic_scroll = False
        return False

    def _on_vadj_upper_changed(self, _adj: Gtk.Adjustment, _pspec) -> None:
        if self._follow_bottom:
            self._schedule_scroll()

    def _on_vadj_value_changed(self, adj: Gtk.Adjustment) -> None:
        val = adj.get_value()
        max_val = max(0.0, adj.get_upper() - adj.get_page_size())
        if not self._programmatic_scroll:
            if val < self._last_vadj_val - 2.0 and val < max_val - 24.0:
                self._follow_bottom = False
            elif val >= max_val - 24.0:
                self._follow_bottom = True
        self._last_vadj_val = val

    def _update_caption(
        self,
        result: CaptionResult,
        refine_audio=None,
        mode_snap: str = "ephemeral",
        session_snap: SessionStore | None = None,
    ) -> bool:
        if self._mode == "viewing":
            return False
        if mode_snap != self._mode or session_snap is not self._active_session:
            return False

        self.placeholder.set_visible(False)

        if self._live_card is None:
            self._live_card = CaptionCard(result, on_delete=self._on_delete_card)
            self.list_box.append(self._live_card)
        else:
            self._live_card.update(result)

        if result.is_final:
            finalized_card = self._live_card
            self._history_cards.append(finalized_card)
            self._live_card = None

            entry_id: str | None = None
            target_session: SessionStore | None = None
            if self._mode == "recording" and session_snap is not None:
                entry = TranscriptEntry.new(
                    language=result.language,
                    original=result.original,
                    translation=result.translation,
                    refined=False,
                )
                session_snap.append(entry)
                entry_id = entry.id
                target_session = session_snap
                finalized_card.set_entry(entry_id, self._on_delete_card)
                row = self._session_rows.get(session_snap.path)
                if row is not None:
                    row.set_line_count(len(session_snap.entries))
            else:
                finalized_card.set_entry(None, self._on_delete_card)
                while len(self._history_cards) > MAX_HISTORY_ITEMS:
                    oldest = self._history_cards.pop(0)
                    self.list_box.remove(oldest)

            if refine_audio is not None:
                try:
                    self._refine_queue.put_nowait(
                        (finalized_card, refine_audio, self.source_language, target_session, entry_id)
                    )
                except queue.Full:
                    pass

        self._refresh_status()
        self._schedule_scroll()
        return False

    def _apply_refinement(self, card: CaptionCard, result: CaptionResult) -> bool:
        if card.get_parent() is not None:
            card.update(result)
            self._schedule_scroll()
        return False

    def _on_pipeline_ready(self, resolved_src: str) -> bool:
        self._model_ready = True
        if not self._history_cards and self._live_card is None and self._mode == "ephemeral":
            self.placeholder.set_text("Listening — waiting for speech...")
        self._refresh_status()
        return False

    def _on_pipeline_error(self, msg: str) -> bool:
        self._init_error = msg
        if not self._history_cards and self._live_card is None:
            self.placeholder.set_text(msg)
        self._refresh_status()
        return False

    def _refine_loop(self) -> None:
        try:
            refiner = BilingualTranscriber(
                model_size="medium",
                device=self.device,
                compute_type=self.compute_type,
                use_vad=True,
            )
        except Exception:
            return

        while not self._stop_worker.is_set():
            try:
                item = self._refine_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            card, audio, lang, session, entry_id = item
            with self._refine_lock:
                self._inflight_refine += 1
            GLib.idle_add(self._refresh_status)
            try:
                refined = refiner.process(audio, source_language=lang, is_final=True)
                if refined is not None:
                    if session is not None and entry_id is not None:
                        if not session.update(
                            entry_id,
                            refined.language,
                            refined.original,
                            refined.translation,
                            refined=True,
                        ):
                            continue
                    GLib.idle_add(self._apply_refinement, card, refined)
            except Exception:
                pass
            finally:
                with self._refine_lock:
                    self._inflight_refine = max(0, self._inflight_refine - 1)
                GLib.idle_add(self._refresh_status)

    def _run_pipeline(self) -> None:
        try:
            transcriber = BilingualTranscriber(
                model_size="small",
                device=self.device,
                compute_type=self.compute_type,
                use_vad=False,
                translate_every_n_partials=2,
            )
            threading.Thread(target=self._refine_loop, daemon=True).start()
            self.capture = AudioCapture(source=self.source, rms_threshold=self.rms_threshold)
            resolved_src = self.capture.start()
            GLib.idle_add(self._on_pipeline_ready, resolved_src)
        except Exception as exc:
            GLib.idle_add(self._on_pipeline_error, f"Failed to start: {exc}")
            return

        while not self._stop_worker.is_set():
            try:
                audio, is_final = self.capture.queue.get(timeout=0.25)
            except Exception:
                continue
            while not is_final and not self.capture.queue.empty():
                try:
                    audio, is_final = self.capture.queue.get_nowait()
                except Exception:
                    break
            if self._reset_partial.is_set():
                self._reset_partial.clear()
                transcriber.reset_partial()
            mode_snap = self._mode
            session_snap = self._active_session
            if mode_snap == "viewing":
                transcriber.reset_partial()
                continue
            try:
                t0 = time.perf_counter()
                result = transcriber.process(
                    audio,
                    source_language=self.source_language,
                    is_final=is_final,
                )
                if result is not None:
                    self._last_latency_ms = int((time.perf_counter() - t0) * 1000)
                    refine_audio = audio if is_final else None
                    GLib.idle_add(
                        self._update_caption,
                        result,
                        refine_audio,
                        mode_snap,
                        session_snap,
                    )
            except Exception as exc:
                GLib.idle_add(self._on_pipeline_error, f"Inference error: {exc}")


def launch_gui(
    source: str,
    language: str,
    device: str,
    compute_type: str,
    rms_threshold: float,
    mcp_status_fn: object | None = None,
) -> int:
    app = Adw.Application(application_id="dev.darsu.LiveCaptions")

    def on_activate(adw_app: Adw.Application) -> None:
        existing = adw_app.get_active_window()
        if existing is not None:
            existing.present()
            return
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.PREFER_DARK)
        provider = Gtk.CssProvider()
        provider.load_from_string(APP_CSS)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )
        win = SubtitleWindow(
            adw_app,
            source=source,
            language=language,
            device=device,
            compute_type=compute_type,
            rms_threshold=rms_threshold,
            mcp_status_fn=mcp_status_fn,
        )
        win.present()

    app.connect("activate", on_activate)
    return app.run(None)
