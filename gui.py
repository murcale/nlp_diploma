import collections
import csv
import os
from datetime import datetime

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np

from config import (
    C_BG, C_SURFACE, C_SURFACE2, C_BORDER, C_TEXT, C_MUTED,
    C_ACCENT, C_POS, C_NEU, C_NEG, C_WARN, C_SPAM,
    SENTIMENT_MAP, SENTIMENT_COLOR,
    SENT_OPTIONS, TOPIC_OPTIONS, MODEL_OPTIONS, MODEL_KEYS,
    HISTORY_FILE, CORRECTIONS_FILE,
)
from preprocessing import preprocess, extract_pos_bigrams, is_spam
from inference import ensemble_predict, bert_topic_predict, fasttext_predict, load_models


class App(tk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master, bg=C_BG)
        self.master = master
        self.pack(fill="both", expand=True)
        self._configure_root()
        self.sent_models, self.topic_model = load_models()
        self._history_cache: list[dict] = self._load_history()
        self._build_ui()

    # ============================================================
    # Настройка окна
    # ============================================================

    def _configure_root(self):
        self.master.title("Анализ тональности и темы обращений")
        self.master.configure(bg=C_BG)
        self.master.geometry("900x680")
        self.master.minsize(700, 560)
        self.master.resizable(True, True)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TCombobox",
            fieldbackground=C_SURFACE2, background=C_SURFACE2,
            foreground=C_TEXT, selectbackground=C_ACCENT,
            bordercolor=C_BORDER, arrowcolor=C_TEXT,
            padding=6, font=("Segoe UI", 10),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", C_SURFACE2)],
            foreground=[("readonly", C_TEXT)],
            background=[("readonly", C_SURFACE2)],
        )

    # ============================================================
    # История: чтение / запись
    # ============================================================

    def _load_history(self) -> list[dict]:
        rows = []
        if not os.path.exists(HISTORY_FILE):
            return rows
        try:
            with open(HISTORY_FILE, encoding="utf-8-sig") as f:
                for row in csv.reader(f):
                    if len(row) == 4:
                        rows.append({
                            "dt": row[0], "text": row[1],
                            "ml_sent": row[2], "ml_topic": row[3],
                            "human_sent": "", "human_topic": "",
                        })
                    elif len(row) == 6:
                        rows.append({
                            "dt": row[0], "text": row[1],
                            "ml_sent": row[2], "ml_topic": row[3],
                            "human_sent": row[4], "human_topic": row[5],
                        })
        except Exception:
            pass
        return rows

    def _effective_sent(self, item: dict) -> str:
        return item["human_sent"] if item["human_sent"] else item["ml_sent"]

    def _effective_topic(self, item: dict) -> str:
        return item["human_topic"] if item["human_topic"] else item["ml_topic"]

    def _save_to_history(self, text: str, sentiment: str, topic: str):
        entry = {
            "dt": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "text": text,
            "ml_sent": sentiment, "ml_topic": topic,
            "human_sent": "", "human_topic": "",
        }
        self._history_cache.append(entry)
        with open(HISTORY_FILE, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([
                entry["dt"], text, sentiment, topic, "", ""
            ])

    def _rewrite_history(self):
        """Перезаписывает history.csv целиком — нужно после правки записи."""
        with open(HISTORY_FILE, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            for item in self._history_cache:
                w.writerow([
                    item["dt"], item["text"],
                    item["ml_sent"], item["ml_topic"],
                    item["human_sent"], item["human_topic"],
                ])

    def _save_correction(self, text: str, human_sent: str):
        """Сохраняет исправленный пример в corrections.csv (не спам)."""
        if human_sent == "спам":
            return
        sent_to_id = {"нейтральная": 0, "позитивная": 1, "негативная": 2}
        label = sent_to_id.get(human_sent)
        if label is None:
            return
        clean = preprocess(text)
        if not clean.strip():
            return
        with open(CORRECTIONS_FILE, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([clean, label])

    # ============================================================
    # Построение UI
    # ============================================================

    def _build_ui(self):
        # --- Шапка ---
        hdr = tk.Frame(self, bg=C_SURFACE, pady=14)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="Анализ тональности и темы обращений",
            bg=C_SURFACE, fg=C_TEXT, font=("Segoe UI Semibold", 18, "bold"),
        ).pack(side="left", padx=20)

        # --- Основной контент ---
        content = tk.Frame(self, bg=C_BG)
        content.pack(fill="both", expand=True, padx=20, pady=16)

        left = tk.Frame(content, bg=C_BG)
        left.pack(side="left", fill="both", expand=True)

        # Выбор модели
        row_model = tk.Frame(left, bg=C_BG)
        row_model.pack(fill="x", pady=(0, 10))
        tk.Label(row_model, text="Модель:", bg=C_BG, fg=C_MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        self.model_var = tk.StringVar(value=MODEL_OPTIONS[0])
        ttk.Combobox(
            row_model, textvariable=self.model_var,
            values=MODEL_OPTIONS, state="readonly", width=34,
        ).pack(side="left", padx=(8, 0))

        # Поле ввода
        input_card = tk.Frame(left, bg=C_SURFACE, bd=0,
                              highlightthickness=1, highlightbackground=C_BORDER)
        input_card.pack(fill="x", pady=(0, 8))
        tk.Label(input_card, text="Текст обращения", bg=C_SURFACE, fg=C_MUTED,
                 font=("Segoe UI", 8), anchor="w").pack(fill="x", padx=12, pady=(10, 2))
        self.input_text = tk.Text(
            input_card, height=4, bg=C_SURFACE, fg=C_TEXT,
            font=("Segoe UI", 11), bd=0, wrap="word",
            insertbackground=C_ACCENT, selectbackground=C_ACCENT,
            padx=12, pady=8,
        )
        self.input_text.pack(fill="x")
        self._bind_input_keys()

        self._placeholder = "Введите сообщение и нажмите Enter или кнопку «Анализировать»…"
        self._set_placeholder()
        self.input_text.bind("<FocusIn>",  self._clear_placeholder)
        self.input_text.bind("<FocusOut>", self._restore_placeholder)
        self.input_text.bind("<Return>", lambda e: (self._on_analyze(), "break"))

        # Кнопка анализа
        tk.Button(
            left, text="▶  Анализировать", command=self._on_analyze,
            bg=C_ACCENT, fg="white", activebackground="#5753d4",
            font=("Segoe UI Semibold", 11, "bold"),
            relief="flat", bd=0, padx=20, pady=10, cursor="hand2",
        ).pack(fill="x", pady=(0, 14))

        # Карточка результата
        self._build_result_card(left)

        # Статус
        self.lbl_status = tk.Label(left, text="", bg=C_BG, fg=C_MUTED,
                                   font=("Segoe UI", 8), anchor="w")
        self.lbl_status.pack(fill="x", pady=(6, 0))

        # Временной график
        self._build_trend_widget(left)

        # Правая панель истории
        right = tk.Frame(content, bg=C_SURFACE, width=270,
                         highlightthickness=1, highlightbackground=C_BORDER)
        right.pack(side="right", fill="both", padx=(16, 0))
        right.pack_propagate(False)
        self._build_history_panel(right)

    def _bind_input_keys(self):
        def _copy(e):
            try:
                self.input_text.event_generate("<<Copy>>")
            except Exception:
                pass
            return "break"

        def _paste(e):
            try:
                if getattr(self, "_has_placeholder", False):
                    self.input_text.delete("1.0", "end")
                    self.input_text.config(fg=C_TEXT)
                    self._has_placeholder = False
                self.input_text.insert(tk.INSERT, self.master.clipboard_get())
            except Exception:
                pass
            return "break"

        def _select_all(e):
            self.input_text.tag_add("sel", "1.0", "end")
            self.input_text.mark_set("insert", "1.0")
            return "break"

        self.input_text.bind("<Control-c>", _copy)
        self.input_text.bind("<Control-v>", _paste)
        self.input_text.bind("<Control-a>", _select_all)

    def _build_result_card(self, parent):
        card = tk.Frame(parent, bg=C_SURFACE, bd=0,
                        highlightthickness=1, highlightbackground=C_BORDER)
        card.pack(fill="x")

        self.accent_bar = tk.Frame(card, bg=C_BORDER, height=4)
        self.accent_bar.pack(fill="x")

        inner = tk.Frame(card, bg=C_SURFACE, padx=16, pady=14)
        inner.pack(fill="x")

        row_sent = tk.Frame(inner, bg=C_SURFACE)
        row_sent.pack(fill="x", pady=(0, 6))

        self.lbl_emoji = tk.Label(row_sent, text="—", bg=C_SURFACE, fg=C_TEXT,
                                  font=("Segoe UI Emoji", 28))
        self.lbl_emoji.pack(side="left", padx=(0, 12))

        right_sent = tk.Frame(row_sent, bg=C_SURFACE)
        right_sent.pack(side="left", fill="x", expand=True)
        self.lbl_sentiment = tk.Label(
            right_sent, text="Ожидание анализа", bg=C_SURFACE, fg=C_MUTED,
            font=("Segoe UI Semibold", 14, "bold"), anchor="w",
        )
        self.lbl_sentiment.pack(fill="x")
        self.lbl_conf = tk.Label(right_sent, text="", bg=C_SURFACE, fg=C_MUTED,
                                 font=("Segoe UI", 9), anchor="w")
        self.lbl_conf.pack(fill="x")

        bar_bg = tk.Frame(inner, bg=C_SURFACE2, height=6)
        bar_bg.pack(fill="x", pady=(2, 8))
        self.conf_bar = tk.Frame(bar_bg, bg=C_ACCENT, height=6)
        self.conf_bar.place(x=0, y=0, relheight=1.0, relwidth=0.0)

        tk.Frame(inner, bg=C_BORDER, height=1).pack(fill="x", pady=(0, 8))

        row_topic = tk.Frame(inner, bg=C_SURFACE)
        row_topic.pack(fill="x")
        tk.Label(row_topic, text="Тема:", bg=C_SURFACE, fg=C_MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        self.lbl_topic = tk.Label(row_topic, text="—", bg=C_SURFACE, fg=C_TEXT,
                                  font=("Segoe UI", 10, "bold"))
        self.lbl_topic.pack(side="left", padx=(6, 0))

    def _build_history_panel(self, parent):
        hist_header = tk.Frame(parent, bg=C_SURFACE2, pady=8)
        hist_header.pack(fill="x")
        tk.Label(hist_header, text="История", bg=C_SURFACE2, fg=C_TEXT,
                 font=("Segoe UI Semibold", 11, "bold")).pack(side="left", padx=12)
        tk.Button(
            hist_header, text="График", bg=C_SURFACE2, fg=C_ACCENT,
            activebackground=C_SURFACE2, activeforeground=C_ACCENT,
            font=("Segoe UI", 9), relief="flat", bd=0, cursor="hand2",
            command=self._show_chart,
        ).pack(side="right", padx=8)

        self.hist_frame = tk.Frame(parent, bg=C_SURFACE)
        self.hist_frame.pack(fill="both", expand=True)
        self._refresh_history_panel()

    # ============================================================
    # Placeholder
    # ============================================================

    def _set_placeholder(self):
        self.input_text.insert("1.0", self._placeholder)
        self.input_text.config(fg=C_MUTED)
        self._has_placeholder = True

    def _clear_placeholder(self, _event=None):
        if getattr(self, "_has_placeholder", False):
            self.input_text.delete("1.0", "end")
            self.input_text.config(fg=C_TEXT)
            self._has_placeholder = False

    def _restore_placeholder(self, _event=None):
        if not self.input_text.get("1.0", "end").strip():
            self._set_placeholder()

    # ============================================================
    # Временной график (inline)
    # ============================================================

    def _build_trend_widget(self, parent):
        trend_card = tk.Frame(parent, bg=C_SURFACE, bd=0,
                              highlightthickness=1, highlightbackground=C_BORDER)
        trend_card.pack(fill="both", expand=True, pady=(10, 0))

        ctrl = tk.Frame(trend_card, bg=C_SURFACE2, pady=6)
        ctrl.pack(fill="x")

        tk.Label(ctrl, text="Период:", bg=C_SURFACE2, fg=C_MUTED,
                 font=("Segoe UI", 8)).pack(side="left", padx=(10, 4))
        self._trend_period = tk.StringVar(value="неделя")
        period_cb = ttk.Combobox(
            ctrl, textvariable=self._trend_period,
            values=["день", "неделя", "месяц", "год", "своя дата"],
            state="readonly", width=10,
        )
        period_cb.pack(side="left", padx=(0, 8))

        # Поля кастомной даты (скрыты по умолчанию)
        self._trend_date_frame = tk.Frame(ctrl, bg=C_SURFACE2)
        for label_text, attr, default in [
            ("с",  "_trend_date_from", "2024-01-01"),
            ("по", "_trend_date_to",   datetime.now().strftime("%Y-%m-%d")),
        ]:
            tk.Label(self._trend_date_frame, text=label_text, bg=C_SURFACE2,
                     fg=C_MUTED, font=("Segoe UI", 8)).pack(side="left", padx=(0, 3))
            entry = tk.Entry(
                self._trend_date_frame, width=10,
                bg=C_SURFACE, fg=C_TEXT, insertbackground=C_TEXT,
                relief="flat", font=("Segoe UI", 8),
                highlightthickness=1, highlightbackground=C_BORDER,
            )
            entry.insert(0, default)
            entry.pack(side="left", padx=(0, 4))
            setattr(self, attr, entry)

        tk.Label(ctrl, text="Тональность:", bg=C_SURFACE2, fg=C_MUTED,
                 font=("Segoe UI", 8)).pack(side="left", padx=(8, 4))
        self._trend_sent = tk.StringVar(value="все")
        sent_cb = ttk.Combobox(
            ctrl, textvariable=self._trend_sent,
            values=["все", "позитивная", "нейтральная", "негативная", "спам"],
            state="readonly", width=11,
        )
        sent_cb.pack(side="left", padx=(0, 8))

        tk.Label(ctrl, text="Тема:", bg=C_SURFACE2, fg=C_MUTED,
                 font=("Segoe UI", 8)).pack(side="left", padx=(0, 4))
        self._trend_topic = tk.StringVar(value="все")
        topic_cb = ttk.Combobox(
            ctrl, textvariable=self._trend_topic,
            values=["все"] + TOPIC_OPTIONS, state="readonly", width=18,
        )
        topic_cb.pack(side="left", padx=(0, 8))

        tk.Button(
            ctrl, text="↻", command=self._refresh_trend,
            bg=C_ACCENT, fg="white", relief="flat", bd=0,
            font=("Segoe UI", 10, "bold"), padx=8, pady=2,
            cursor="hand2", activebackground="#5753d4",
        ).pack(side="left")

        self._trend_canvas_frame = tk.Frame(trend_card, bg=C_SURFACE)
        self._trend_canvas_frame.pack(fill="both", expand=True)
        self._trend_fig = None
        self._trend_mpl_canvas = None

        def _on_period_change(*_):
            if self._trend_period.get() == "своя дата":
                self._trend_date_frame.pack(side="left", padx=(0, 8))
            else:
                self._trend_date_frame.pack_forget()
            self._refresh_trend()

        period_cb.bind("<<ComboboxSelected>>", _on_period_change)
        sent_cb.bind("<<ComboboxSelected>>",   lambda *_: self._refresh_trend())
        topic_cb.bind("<<ComboboxSelected>>",  lambda *_: self._refresh_trend())
        self._refresh_trend()

    def _refresh_trend(self):
        from datetime import timedelta, timedelta as td

        now    = datetime.now()
        period = self._trend_period.get()

        if period == "день":
            date_from, freq, fmt = now - timedelta(days=1),   "H",  "%H:00"
        elif period == "неделя":
            date_from, freq, fmt = now - timedelta(weeks=1),  "D",  "%d.%m"
        elif period == "месяц":
            date_from, freq, fmt = now - timedelta(days=30),  "D",  "%d.%m"
        elif period == "год":
            date_from, freq, fmt = now - timedelta(days=365), "W",  "%d.%m"
        else:
            try:
                date_from = datetime.strptime(self._trend_date_from.get().strip(), "%Y-%m-%d")
                now       = datetime.strptime(self._trend_date_to.get().strip(), "%Y-%m-%d")\
                                    .replace(hour=23, minute=59, second=59)
            except ValueError:
                return
            span = (now - date_from).days
            if   span <= 1:   freq, fmt = "H",  "%H:00"
            elif span <= 31:  freq, fmt = "D",  "%d.%m"
            elif span <= 366: freq, fmt = "W",  "%d.%m"
            else:             freq, fmt = "ME", "%m.%Y"

        date_to    = now
        filt_sent  = self._trend_sent.get()
        filt_topic = self._trend_topic.get()

        filtered = []
        for item in self._history_cache:
            try:
                dt = datetime.fromisoformat(item["dt"])
            except Exception:
                continue
            if not (date_from <= dt <= date_to):
                continue
            if filt_sent  != "все" and self._effective_sent(item)  != filt_sent:
                continue
            if filt_topic != "все" and self._effective_topic(item) != filt_topic:
                continue
            filtered.append(dt)

        step_map = {"H": td(hours=1), "D": td(days=1), "W": td(weeks=1), "ME": td(days=30)}
        step = step_map[freq]

        if   freq == "H":  aligned = date_from.replace(minute=0, second=0, microsecond=0)
        elif freq in ("D","W"): aligned = date_from.replace(hour=0, minute=0, second=0, microsecond=0)
        else: aligned = date_from.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

        buckets, cur = [], aligned
        while cur <= date_to + step:
            buckets.append(cur); cur += step
        if len(buckets) < 2:
            buckets.append(aligned + step)

        counts = [0] * (len(buckets) - 1)
        for dt in filtered:
            for i in range(len(buckets) - 1):
                if buckets[i] <= dt < buckets[i + 1]:
                    counts[i] += 1; break

        bucket_labels = [b.strftime(fmt) for b in buckets[:-1]]

        for w in self._trend_canvas_frame.winfo_children():
            w.destroy()
        if self._trend_fig:
            plt.close(self._trend_fig)

        fig, ax = plt.subplots(figsize=(5, 2.2), facecolor=C_SURFACE)
        ax.set_facecolor(C_SURFACE)

        if counts and any(c > 0 for c in counts):
            color = SENTIMENT_COLOR.get(filt_sent, C_ACCENT)
            xs    = list(range(len(counts)))
            ax.plot(xs, counts, color=color, linewidth=2, marker="o",
                    markersize=4, markerfacecolor=color)
            ax.fill_between(xs, counts, alpha=0.15, color=color)
            step_lbl = max(1, len(bucket_labels) // 6)
            ax.set_xticks(xs[::step_lbl])
            ax.set_xticklabels(bucket_labels[::step_lbl],
                               rotation=30, ha="right", color=C_MUTED, fontsize=7)
        else:
            ax.text(0.5, 0.5, "Нет данных за период",
                    ha="center", va="center", color=C_MUTED,
                    fontsize=9, transform=ax.transAxes)
            ax.set_xticks([])

        ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
        ax.tick_params(colors=C_MUTED, labelsize=7)
        ax.yaxis.set_tick_params(labelcolor=C_MUTED)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)
        ax.set_ylabel("Кол-во", color=C_MUTED, fontsize=7)
        ax.set_title(f"Обращений за период: {sum(counts)}", color=C_TEXT, fontsize=8, pad=4)
        fig.tight_layout(pad=0.8)

        self._trend_fig = fig
        mpl_canvas = FigureCanvasTkAgg(fig, master=self._trend_canvas_frame)
        mpl_canvas.draw()
        mpl_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._trend_mpl_canvas = mpl_canvas

    # ============================================================
    # Панель истории
    # ============================================================

    def _refresh_history_panel(self):
        for w in self.hist_frame.winfo_children():
            w.destroy()

        canvas = tk.Canvas(self.hist_frame, bg=C_SURFACE, bd=0, highlightthickness=0)
        _sb    = tk.Scrollbar(self.hist_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=_sb.set)
        canvas.pack(fill="both", expand=True)

        inner      = tk.Frame(canvas, bg=C_SURFACE)
        canvas_win = canvas.create_window((0, 0), window=inner, anchor="nw")

        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_win, width=e.width))
        inner.bind("<Configure>",  lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        def _scroll(e):
            canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        canvas.bind("<MouseWheel>", _scroll)

        items = list(reversed(self._history_cache[-50:]))
        if not items:
            tk.Label(inner, text="Пока пусто", bg=C_SURFACE, fg=C_MUTED,
                     font=("Segoe UI", 9)).pack(pady=20)
            return

        for item in items:
            eff_sent  = self._effective_sent(item)
            eff_topic = self._effective_topic(item)
            color     = SENTIMENT_COLOR.get(eff_sent, C_MUTED)
            edited    = bool(item["human_sent"] or item["human_topic"])

            row = tk.Frame(inner, bg=C_SURFACE, pady=5, cursor="hand2")
            row.pack(fill="x", padx=8, pady=1)

            dot = tk.Label(row, text="●", bg=C_SURFACE, fg=color,
                           font=("Segoe UI", 9), cursor="hand2")
            dot.pack(side="left", padx=(0, 6))

            col = tk.Frame(row, bg=C_SURFACE, cursor="hand2")
            col.pack(side="left", fill="x", expand=True)

            preview  = (item["text"][:36] + "…") if len(item["text"]) > 38 else item["text"]
            lbl_text = tk.Label(col, text=preview, bg=C_SURFACE, fg=C_TEXT,
                                font=("Segoe UI", 8), anchor="w", wraplength=155,
                                cursor="hand2")
            lbl_text.pack(fill="x")

            meta_prefix = "<> " if edited else ""
            lbl_meta    = tk.Label(
                col, text=f"{meta_prefix}{eff_sent} · {eff_topic}",
                bg=C_SURFACE, fg=C_ACCENT if edited else C_MUTED,
                font=("Segoe UI", 7), anchor="w", cursor="hand2",
            )
            lbl_meta.pack(fill="x")

            tk.Frame(inner, bg=C_BORDER, height=1).pack(fill="x", padx=8)

            def _make_handlers(r, c, d, lt, lm, it):
                def on_enter(_e):
                    for w in (r, c, d, lt, lm): w.config(bg=C_SURFACE2)
                def on_leave(_e):
                    for w in (r, c, d, lt, lm): w.config(bg=C_SURFACE)
                def on_click(_e):
                    self._show_detail(it)
                for w in (r, c, d, lt, lm):
                    w.bind("<Enter>",      on_enter)
                    w.bind("<Leave>",      on_leave)
                    w.bind("<Button-1>",   on_click)
                    w.bind("<MouseWheel>", _scroll)

            _make_handlers(row, col, dot, lbl_text, lbl_meta, item)

    # ============================================================
    # Детальное окно записи
    # ============================================================

    def _show_detail(self, item: dict):
        eff_sent  = self._effective_sent(item)
        color     = SENTIMENT_COLOR.get(eff_sent, C_MUTED)
        emoji_map = {"позитивная": ":)", "нейтральная": ":/", "негативная": ">:(", "спам": "[?]"}

        win = tk.Toplevel(self)
        win.title("Детали записи")
        win.configure(bg=C_BG)
        win.geometry("500x520")
        win.resizable(False, False)
        win.grab_set()

        self._detail_bar = tk.Frame(win, bg=color, height=4)
        self._detail_bar.pack(fill="x")

        body = tk.Frame(win, bg=C_BG, padx=24, pady=18)
        body.pack(fill="both", expand=True)

        # --- Оценка ML ---
        tk.Label(body, text="Оценка модели", bg=C_BG, fg=C_MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w")
        ml_card  = tk.Frame(body, bg=C_SURFACE, highlightthickness=1, highlightbackground=C_BORDER)
        ml_card.pack(fill="x", pady=(4, 10))
        ml_inner = tk.Frame(ml_card, bg=C_SURFACE, padx=12, pady=8)
        ml_inner.pack(fill="x")

        ml_color = SENTIMENT_COLOR.get(item["ml_sent"], C_MUTED)
        tk.Label(ml_inner, text=emoji_map.get(item["ml_sent"], ":/"),
                 bg=C_SURFACE, fg=ml_color, font=("Segoe UI", 13)).pack(side="left", padx=(0, 10))
        ml_col = tk.Frame(ml_inner, bg=C_SURFACE)
        ml_col.pack(side="left")
        tk.Label(ml_col, text=item["ml_sent"].capitalize(),
                 bg=C_SURFACE, fg=ml_color,
                 font=("Segoe UI Semibold", 11, "bold"), anchor="w").pack(anchor="w")
        tk.Label(ml_col, text=f"Тема: {item['ml_topic']}",
                 bg=C_SURFACE, fg=C_MUTED,
                 font=("Segoe UI", 8), anchor="w").pack(anchor="w")

        # --- Ручная правка ---
        tk.Label(body, text="Исправить вручную", bg=C_BG, fg=C_MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w")
        edit_card  = tk.Frame(body, bg=C_SURFACE, highlightthickness=1, highlightbackground=C_BORDER)
        edit_card.pack(fill="x", pady=(4, 10))
        edit_inner = tk.Frame(edit_card, bg=C_SURFACE, padx=12, pady=10)
        edit_inner.pack(fill="x")

        for label_text, attr, options, current in [
            ("Тональность:", "sent_var", SENT_OPTIONS,   item["human_sent"]  or item["ml_sent"]),
            ("Тема:",        "topic_var", TOPIC_OPTIONS, item["human_topic"] or item["ml_topic"]),
        ]:
            row = tk.Frame(edit_inner, bg=C_SURFACE)
            row.pack(fill="x", pady=(0, 6))
            tk.Label(row, text=label_text, bg=C_SURFACE, fg=C_MUTED,
                     font=("Segoe UI", 9), width=12, anchor="w").pack(side="left")
            var = tk.StringVar(value=current)
            setattr(self, f"_detail_{attr}", var)
            ttk.Combobox(row, textvariable=var, values=options,
                         state="readonly", width=18).pack(side="left", padx=(6, 0))

        sent_var  = self._detail_sent_var
        topic_var = self._detail_topic_var

        lbl_saved = tk.Label(body, text="", bg=C_BG, fg=C_POS, font=("Segoe UI", 8))
        lbl_saved.pack(anchor="w", pady=(0, 2))

        # --- Текст сообщения ---
        tk.Frame(body, bg=C_BORDER, height=1).pack(fill="x", pady=(2, 8))
        tk.Label(body, text="Сообщение:", bg=C_BG, fg=C_MUTED,
                 font=("Segoe UI", 8), anchor="w").pack(anchor="w")
        txt = tk.Text(body, bg=C_SURFACE, fg=C_TEXT, font=("Segoe UI", 10),
                      bd=0, relief="flat", wrap="word", height=4,
                      padx=10, pady=8, highlightthickness=1, highlightbackground=C_BORDER)
        txt.pack(fill="x", pady=(4, 0))
        txt.insert("1.0", item["text"])
        txt.config(state="disabled")
        tk.Label(body, text=f"Дата: {item['dt']}", bg=C_BG, fg=C_MUTED,
                 font=("Segoe UI", 7)).pack(anchor="w", pady=(4, 0))

        # --- Кнопки ---
        btn_row = tk.Frame(body, bg=C_BG)
        btn_row.pack(fill="x", pady=(12, 0))

        def _on_save():
            item["human_sent"]  = sent_var.get()
            item["human_topic"] = topic_var.get()
            self._rewrite_history()
            self._save_correction(item["text"], item["human_sent"])
            self._refresh_history_panel()
            self._detail_bar.config(bg=SENTIMENT_COLOR.get(item["human_sent"], C_MUTED))
            lbl_saved.config(text="✓ Сохранено")

        def _on_reset():
            item["human_sent"]  = ""
            item["human_topic"] = ""
            self._rewrite_history()
            self._refresh_history_panel()
            sent_var.set(item["ml_sent"])
            topic_var.set(item["ml_topic"])
            self._detail_bar.config(bg=SENTIMENT_COLOR.get(item["ml_sent"], C_MUTED))
            lbl_saved.config(text="✓ Сброшено до ML")

        for text_btn, cmd, bg, fg, side, px in [
            ("Сохранить правку", _on_save,  C_ACCENT,   "white",  "left",  (0, 0)),
            ("Сбросить",         _on_reset, C_SURFACE2, C_MUTED,  "left",  (8, 0)),
            ("Закрыть",          win.destroy, C_SURFACE2, C_TEXT, "right", (0, 0)),
        ]:
            tk.Button(
                btn_row, text=text_btn, command=cmd,
                bg=bg, fg=fg, relief="flat", bd=0,
                font=("Segoe UI", 9), padx=14, pady=6, cursor="hand2",
            ).pack(side=side, padx=px)

    # ============================================================
    # Анализ
    # ============================================================

    def _on_analyze(self):
        text = self.input_text.get("1.0", "end").strip()
        if not text or text == self._placeholder:
            return

        # Спам
        if is_spam(text):
            self._update_result("нейтральная", 0.0, "спам")
            self.lbl_conf.config(text="Текст определён как спам")
            self.lbl_status.config(text="Спам: бессмысленный набор символов")
            self._save_to_history(text, "спам", "спам")
            self._refresh_history_panel()
            self._refresh_trend()
            self._clear_input()
            return

        clean = preprocess(text)
        if not clean.strip():
            self._update_result("нейтральная", 0.0, "неопределено")
            self.lbl_conf.config(text="Нет русского текста для анализа")
            self.lbl_status.config(text="Текст не содержит русских слов — результат неопределён")
            self._clear_input()
            return

        model_key = MODEL_KEYS[self.model_var.get()]
        try:
            pred_id, confidence, accuracy_label = self._run_model(model_key, clean)
            sentiment = SENTIMENT_MAP[pred_id]
            topic, _  = bert_topic_predict(self.topic_model, clean)

            self._update_result(sentiment, confidence, topic)
            self._save_to_history(text, sentiment, topic)
            self._refresh_history_panel()
            self._refresh_trend()
            self.lbl_status.config(text=accuracy_label)
            self._clear_input()

        except Exception as e:
            self.lbl_status.config(text=f"Ошибка: {e}")

    def _run_model(self, model_key: str, clean: str) -> tuple[int, float, str]:
        if model_key == "ENS":
            pred_id, confidence = ensemble_predict(self.sent_models, clean)
            return pred_id, confidence, "Ансамбль"

        sent_pack = self.sent_models[model_key]
        model     = sent_pack["model"]
        model_acc = sent_pack.get("accuracy")

        if model_key == "old":
            df       = pd.DataFrame([{"clean": clean, "pos": extract_pos_bigrams(clean)}])
            proba    = model.predict_proba(df)[0]
            pred_id  = int(model.predict(df)[0])
            confidence = float(proba[pred_id])
        elif model_key == "FT":
            pred_id, confidence = fasttext_predict(model, clean)
        else:
            proba      = model.predict_proba([clean])[0]
            pred_id    = int(np.argmax(proba))
            confidence = float(proba[pred_id])

        label = f"Accuracy модели: {model_acc * 100:.2f}%" if model_acc else ""
        return pred_id, confidence, label

    def _clear_input(self):
        self.input_text.delete("1.0", "end")
        self._has_placeholder = False

    # ============================================================
    # Обновление карточки результата
    # ============================================================

    def _update_result(self, sentiment: str, confidence: float, topic: str):
        color     = SENTIMENT_COLOR.get(sentiment, C_MUTED)
        emoji_map = {"позитивная": ":)", "нейтральная": ":/", "негативная": ">:(", "спам": "[?]"}

        self.accent_bar.config(bg=color)
        self.lbl_emoji.config(text=emoji_map.get(sentiment, ":/"))
        self.lbl_sentiment.config(text=sentiment.capitalize(), fg=color)
        self.lbl_conf.config(text=f"Уверенность: {confidence:.1%}")
        self.lbl_topic.config(text=topic)
        self.conf_bar.config(bg=color)
        self._animate_bar(0.0, confidence, steps=30)

    def _animate_bar(self, current: float, target: float, steps: int):
        if steps <= 0:
            self.conf_bar.place(relwidth=target)
            return
        nxt = current + (target - current) / steps
        self.conf_bar.place(relwidth=nxt)
        self.after(16, lambda: self._animate_bar(nxt, target, steps - 1))

    # ============================================================
    # График тем (popup)
    # ============================================================

    def _show_chart(self):
        if not self._history_cache:
            return

        cnt    = collections.Counter(self._effective_topic(i) for i in self._history_cache)
        labels = list(cnt.keys())
        values = list(cnt.values())

        win = tk.Toplevel(self)
        win.title("Распределение тем")
        win.configure(bg=C_BG)
        win.geometry("700x420")

        palette = [C_ACCENT, C_POS, C_NEG, C_NEU, C_WARN,
                   "#a78bfa", "#34d399", "#fb923c", C_SPAM, "#e879f9"]
        fig, ax = plt.subplots(figsize=(7, 4), facecolor=C_SURFACE)
        ax.set_facecolor(C_SURFACE)
        bars = ax.bar(labels, values, color=palette[:len(labels)], edgecolor="none", width=0.6)
        ax.set_ylabel("Количество", color=C_MUTED, fontsize=9)
        ax.tick_params(colors=C_MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", color=C_TEXT, fontsize=8)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(val), ha="center", va="bottom", color=C_TEXT, fontsize=9)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=16, pady=16)
        tk.Button(win, text="Закрыть", command=win.destroy,
                  bg=C_ACCENT, fg="white", relief="flat", bd=0,
                  font=("Segoe UI", 9), padx=16, pady=6).pack(pady=(0, 12))
