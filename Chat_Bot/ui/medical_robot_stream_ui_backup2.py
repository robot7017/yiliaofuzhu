#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Modern replacement UI for the current Tkinter voice dialogue project.

Usage
-----
1. Put this file into your project under:
   ui/medical_robot_stream_ui.py
   (replace the old file after backing it up)

2. Optional but recommended:
   pip install ttkbootstrap

3. Run:
   python main.py
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from datetime import datetime
from pathlib import Path

from core.stream_controller import StreamController

try:
    import ttkbootstrap as ttkb
    HAS_BOOTSTRAP = True
except Exception:
    HAS_BOOTSTRAP = False


class MedicalRobotStreamUI:
    def __init__(self, root):
        self.root = root
        self.root.title("智护夜巡 · 实时语音对话系统")
        self.root.geometry("1360x860")
        self.root.minsize(1180, 760)

        # optional theme polish
        self.style = ttk.Style()
        try:
            if HAS_BOOTSTRAP:
                # when root is a normal tk.Tk(), ttkbootstrap theme can still be used if available
                self.style.theme_use("flatly")
            else:
                self.style.theme_use("clam")
        except Exception:
            pass

        self._setup_styles()

        # state
        self.input_device_index = None
        self.output_device_index = None
        self.current_language = "粤语"
        self.current_state = "idle"
        self.session_start_time = None
        self.last_broadcast_state = "待机"

        # controller
        self.stream_controller = StreamController(
            input_device_index=self.input_device_index,
            output_device_index=self.output_device_index
        )
        self._setup_callbacks()

        # UI
        self._build_ui()
        self._insert_welcome()
        self._sync_idle_ui()

        # periodic update
        self.root.after(200, self._poll_state)
        self.root.after(1000, self._tick_session_time)

    # =========================
    # styles
    # =========================
    def _setup_styles(self):
        self.root.configure(bg="#eef2f7")

        self.style.configure("App.TFrame", background="#eef2f7")
        self.style.configure("Card.TFrame", background="white", relief="flat")
        self.style.configure("TopTitle.TLabel", font=("Microsoft YaHei UI", 20, "bold"), background="#eef2f7", foreground="#1f2937")
        self.style.configure("TopSub.TLabel", font=("Microsoft YaHei UI", 10), background="#eef2f7", foreground="#6b7280")
        self.style.configure("CardTitle.TLabel", font=("Microsoft YaHei UI", 12, "bold"), background="white", foreground="#111827")
        self.style.configure("CardSub.TLabel", font=("Microsoft YaHei UI", 9), background="white", foreground="#6b7280")
        self.style.configure("MetricLabel.TLabel", font=("Microsoft YaHei UI", 9), background="white", foreground="#6b7280")
        self.style.configure("MetricValue.TLabel", font=("Microsoft YaHei UI", 11, "bold"), background="white", foreground="#111827")
        self.style.configure("Primary.TButton", font=("Microsoft YaHei UI", 11, "bold"), padding=(14, 10))
        self.style.configure("Secondary.TButton", font=("Microsoft YaHei UI", 10), padding=(10, 8))

    # =========================
    # controller callbacks
    # =========================
    def _setup_callbacks(self):
        self.stream_controller.set_state_change_callback(self.on_state_change)
        self.stream_controller.set_transcription_callback(self.on_realtime_transcription)
        self.stream_controller.set_final_result_callback(self.on_final_result)
        self.stream_controller.set_ai_response_callback(self.on_ai_response)
        self.stream_controller.set_error_callback(self.on_error)

    # =========================
    # build ui
    # =========================
    def _build_ui(self):
        outer = ttk.Frame(self.root, style="App.TFrame", padding=16)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=0, minsize=270)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(1, weight=1)

        self._build_topbar(outer)
        self._build_sidebar(outer)
        self._build_main_content(outer)
        self._build_bottom_status(outer)

    def _build_topbar(self, parent):
        top = ttk.Frame(parent, style="App.TFrame")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        top.columnconfigure(0, weight=1)

        left = ttk.Frame(top, style="App.TFrame")
        left.grid(row=0, column=0, sticky="w")
        ttk.Label(left, text="智护夜巡 · 实时语音对话系统", style="TopTitle.TLabel").pack(anchor="w")
        ttk.Label(left, text="现代化桌面界面（保留开始/停止对话、语言切换、设备设置、清除对话、实时识别、AI 回复、状态栏、播报状态）", style="TopSub.TLabel").pack(anchor="w", pady=(4, 0))

        right = ttk.Frame(top, style="App.TFrame")
        right.grid(row=0, column=1, sticky="e")
        self.top_state_label = ttk.Label(right, text="系统就绪", font=("Microsoft YaHei UI", 10, "bold"), foreground="#15803d", background="#eef2f7")
        self.top_state_label.pack(side=tk.RIGHT, padx=(12, 0))
        self.top_broadcast_label = ttk.Label(right, text="播报：待机", font=("Microsoft YaHei UI", 10, "bold"), foreground="#475569", background="#eef2f7")
        self.top_broadcast_label.pack(side=tk.RIGHT)

    def _build_sidebar(self, parent):
        sidebar = ttk.Frame(parent, style="App.TFrame")
        sidebar.grid(row=1, column=0, sticky="nsew", padx=(0, 16))

        self.left_card1 = self._card(sidebar, "系统状态", "全局运行信息")
        self.left_card1.pack(fill=tk.X, pady=(0, 14))

        dot_wrap = ttk.Frame(self.left_card1, style="Card.TFrame")
        dot_wrap.grid(row=2, column=0, sticky="w")
        self.state_canvas = tk.Canvas(dot_wrap, width=18, height=18, highlightthickness=0, bg="white", bd=0)
        self.state_canvas.pack(side=tk.LEFT, padx=(0, 8))
        self.state_circle = self.state_canvas.create_oval(2, 2, 16, 16, fill="#22c55e", outline="#22c55e")
        self.state_desc = ttk.Label(dot_wrap, text="点击开始对话", style="MetricValue.TLabel")
        self.state_desc.pack(side=tk.LEFT)

        self._metric_grid(self.left_card1, 3, "当前模式", "语音对话", "当前语言", self.current_language)
        self.mode_value = self.metric_widgets["当前模式"]
        self.lang_value = self.metric_widgets["当前语言"]

        self._metric_grid(self.left_card1, 4, "会话时长", "00:00:00", "控制器状态", "idle")
        self.session_value = self.metric_widgets["会话时长"]
        self.ctrl_state_value = self.metric_widgets["控制器状态"]

        self.left_card2 = self._card(sidebar, "设备与播报", "当前音频设备和 TTS 状态")
        self.left_card2.pack(fill=tk.X, pady=(0, 14))
        self._metric_single(self.left_card2, 2, "输入设备", "默认设备")
        self._metric_single(self.left_card2, 3, "输出设备", "默认设备")
        self._metric_single(self.left_card2, 4, "播报状态", "待机")
        self.input_device_value = self.metric_widgets["输入设备"]
        self.output_device_value = self.metric_widgets["输出设备"]
        self.broadcast_value = self.metric_widgets["播报状态"]

        self.left_card3 = self._card(sidebar, "提示", "你要保留的功能都还在")
        self.left_card3.pack(fill=tk.BOTH, expand=True)
        tip = (
            "1. 开始对话：点“开始对话”\n"
            "2. 说完后点“停止对话”\n"
            "3. 实时识别会显示在中间左侧\n"
            "4. AI 回复会显示在中间下方\n"
            "5. 播报状态会显示在左侧和右上角\n"
            "6. 设备设置在右侧控制区"
        )
        ttk.Label(self.left_card3, text=tip, style="CardSub.TLabel", justify="left").grid(row=2, column=0, sticky="w")

    def _build_main_content(self, parent):
        main = ttk.Frame(parent, style="App.TFrame")
        main.grid(row=1, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0, minsize=310)
        main.rowconfigure(0, weight=1)

        # center
        center = ttk.Frame(main, style="App.TFrame")
        center.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        center.columnconfigure(0, weight=1)
        center.rowconfigure(0, weight=1)
        center.rowconfigure(1, weight=1)

        recog_card = self._card(center, "实时识别区", "流式识别文本与最终识别内容")
        recog_card.grid(row=0, column=0, sticky="nsew", pady=(0, 16))
        recog_card.rowconfigure(3, weight=1)

        top_line = ttk.Frame(recog_card, style="Card.TFrame")
        top_line.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        top_line.columnconfigure(0, weight=1)

        self.recognition_status_label = ttk.Label(top_line, text="未开始", style="MetricValue.TLabel")
        self.recognition_status_label.grid(row=0, column=0, sticky="w")
        ttk.Button(top_line, text="清空识别区", style="Secondary.TButton", command=self.clear_recognition_area).grid(row=0, column=1, sticky="e")

        self.recognition_text = scrolledtext.ScrolledText(
            recog_card, wrap=tk.WORD, font=("Microsoft YaHei UI", 11),
            bg="#fbfdff", fg="#1f2937", relief=tk.FLAT, borderwidth=0, padx=12, pady=12
        )
        self.recognition_text.grid(row=3, column=0, sticky="nsew")
        self.recognition_text.configure(state="disabled")

        reply_card = self._card(center, "AI 回复区", "AI 文本回复与历史内容")
        reply_card.grid(row=1, column=0, sticky="nsew")
        reply_card.rowconfigure(3, weight=1)

        reply_top = ttk.Frame(reply_card, style="Card.TFrame")
        reply_top.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        reply_top.columnconfigure(0, weight=1)

        self.reply_status_label = ttk.Label(reply_top, text="等待回复", style="MetricValue.TLabel")
        self.reply_status_label.grid(row=0, column=0, sticky="w")
        ttk.Button(reply_top, text="清除对话", style="Secondary.TButton", command=self.clear_conversation).grid(row=0, column=1, sticky="e")

        self.reply_text = scrolledtext.ScrolledText(
            reply_card, wrap=tk.WORD, font=("Microsoft YaHei UI", 11),
            bg="#fbfdff", fg="#1f2937", relief=tk.FLAT, borderwidth=0, padx=12, pady=12
        )
        self.reply_text.grid(row=3, column=0, sticky="nsew")
        self.reply_text.configure(state="disabled")

        # right control panel
        ctrl = ttk.Frame(main, style="App.TFrame")
        ctrl.grid(row=0, column=1, sticky="nsew")
        ctrl.columnconfigure(0, weight=1)

        control_card = self._card(ctrl, "控制面板", "开始/停止、语言切换、设备设置、清除对话")
        control_card.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        self.main_button = ttk.Button(control_card, text="🎤 开始对话", style="Primary.TButton", command=self.toggle_conversation)
        self.main_button.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        row1 = ttk.Frame(control_card, style="Card.TFrame")
        row1.grid(row=3, column=0, sticky="ew")
        row1.columnconfigure(0, weight=1)
        row1.columnconfigure(1, weight=1)

        self.language_button = ttk.Button(row1, text=f"语言：{self.current_language}", style="Secondary.TButton", command=self.toggle_language)
        self.language_button.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(row1, text="🔧 设备设置", style="Secondary.TButton", command=self.show_device_dialog).grid(row=0, column=1, sticky="ew")

        row2 = ttk.Frame(control_card, style="Card.TFrame")
        row2.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        row2.columnconfigure(0, weight=1)
        row2.columnconfigure(1, weight=1)

        ttk.Button(row2, text="🗑️ 清除对话", style="Secondary.TButton", command=self.clear_conversation).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(row2, text="📋 演示填充", style="Secondary.TButton", command=self.load_demo_content).grid(row=0, column=1, sticky="ew")

        voice_card = self._card(ctrl, "播报状态", "对应原项目 speaking 状态")
        voice_card.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        self.voice_progress = ttk.Progressbar(voice_card, mode="indeterminate")
        self.voice_progress.grid(row=2, column=0, sticky="ew")
        self.voice_state_label = ttk.Label(voice_card, text="待机", style="MetricValue.TLabel")
        self.voice_state_label.grid(row=3, column=0, sticky="w", pady=(10, 0))

        runtime_card = self._card(ctrl, "运行摘要", "你可以一眼看到系统现在在干嘛")
        runtime_card.grid(row=2, column=0, sticky="nsew")
        self._metric_grid(runtime_card, 2, "识别状态", "未开始", "回复状态", "等待回复")
        self.summary_recog = self.metric_widgets["识别状态"]
        self.summary_reply = self.metric_widgets["回复状态"]

    def _build_bottom_status(self, parent):
        bottom = ttk.Frame(parent, style="App.TFrame")
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        bottom.columnconfigure(0, weight=1)

        self.bottom_status = ttk.Label(bottom, text="就绪", font=("Microsoft YaHei UI", 9), background="#eef2f7", foreground="#64748b")
        self.bottom_status.grid(row=0, column=0, sticky="w")
        ttk.Label(bottom, text="建议：先点开始对话，说完后点停止对话", font=("Microsoft YaHei UI", 9), background="#eef2f7", foreground="#64748b").grid(row=0, column=1, sticky="e")

    # =========================
    # small ui helpers
    # =========================
    def _card(self, parent, title, subtitle):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=16)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text=title, style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(frame, text=subtitle, style="CardSub.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 12))
        return frame

    def _metric_grid(self, parent, start_row, label1, value1, label2, value2):
        row = ttk.Frame(parent, style="Card.TFrame")
        row.grid(row=start_row, column=0, sticky="ew", pady=(0, 10))
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)

        left = ttk.Frame(row, style="Card.TFrame")
        left.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(left, text=label1, style="MetricLabel.TLabel").pack(anchor="w")
        v1 = ttk.Label(left, text=value1, style="MetricValue.TLabel")
        v1.pack(anchor="w", pady=(4, 0))

        right = ttk.Frame(row, style="Card.TFrame")
        right.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(right, text=label2, style="MetricLabel.TLabel").pack(anchor="w")
        v2 = ttk.Label(right, text=value2, style="MetricValue.TLabel")
        v2.pack(anchor="w", pady=(4, 0))

        if not hasattr(self, "metric_widgets"):
            self.metric_widgets = {}
        self.metric_widgets[label1] = v1
        self.metric_widgets[label2] = v2

    def _metric_single(self, parent, row_num, label, value):
        wrap = ttk.Frame(parent, style="Card.TFrame")
        wrap.grid(row=row_num, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(wrap, text=label, style="MetricLabel.TLabel").pack(anchor="w")
        v = ttk.Label(wrap, text=value, style="MetricValue.TLabel")
        v.pack(anchor="w", pady=(4, 0))

        if not hasattr(self, "metric_widgets"):
            self.metric_widgets = {}
        self.metric_widgets[label] = v

    def _ui(self, fn, *args, **kwargs):
        self.root.after(0, lambda: fn(*args, **kwargs))

    def _append_text(self, widget, text):
        widget.configure(state="normal")
        widget.insert(tk.END, text)
        widget.see(tk.END)
        widget.configure(state="disabled")

    def _replace_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.see(tk.END)
        widget.configure(state="disabled")

    def _timestamp(self):
        return datetime.now().strftime("%H:%M:%S")

    def _insert_welcome(self):
        welcome = (
            "欢迎使用智护夜巡实时语音对话系统。\n"
            "操作顺序：\n"
            "1. 点击“开始对话”\n"
            "2. 对着麦克风说话\n"
            "3. 说完点击“停止对话”\n"
            "4. 等待识别、AI 回复和语音播报\n\n"
        )
        self._replace_text(self.recognition_text, "")
        self._replace_text(self.reply_text, welcome)

    # =========================
    # button actions
    # =========================
    def toggle_conversation(self):
        if self.current_state == "idle":
            self.start_conversation()
        elif self.current_state == "listening":
            self.stop_conversation()
        else:
            messagebox.showinfo("提示", f"当前正在处理中，请稍等。\n当前状态：{self.current_state}")

    def start_conversation(self):
        ok = self.stream_controller.start_conversation()
        if not ok:
            messagebox.showerror("错误", "启动对话失败，请检查麦克风、服务或网络。")

    def stop_conversation(self):
        ok = self.stream_controller.stop_conversation()
        if not ok:
            messagebox.showerror("错误", "停止对话失败。")

    def toggle_language(self):
        languages = ["粤语", "普通话", "英语"]
        idx = languages.index(self.current_language)
        self.current_language = languages[(idx + 1) % len(languages)]
        self.stream_controller.set_language(self.current_language)

        self.language_button.configure(text=f"语言：{self.current_language}")
        self.lang_value.configure(text=self.current_language)
        self.bottom_status.configure(text=f"语言已切换为：{self.current_language}")
        self._append_text(self.reply_text, f"[系统 {self._timestamp()}] 语言已切换为：{self.current_language}\n\n")

    def clear_recognition_area(self):
        self._replace_text(self.recognition_text, "")
        self.recognition_status_label.configure(text="未开始")
        self.summary_recog.configure(text="未开始")
        self.bottom_status.configure(text="已清空识别区")

    def clear_conversation(self):
        if not messagebox.askyesno("确认", "确定要清除对话内容吗？"):
            return

        self._replace_text(self.recognition_text, "")
        self._replace_text(self.reply_text, "")
        self.stream_controller.clear_conversation_history()
        self._insert_welcome()
        self.bottom_status.configure(text="对话已清除")
        self.recognition_status_label.configure(text="未开始")
        self.reply_status_label.configure(text="等待回复")
        self.summary_recog.configure(text="未开始")
        self.summary_reply.configure(text="等待回复")
        self._set_broadcast_state("待机")

    def show_device_dialog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("设备设置")
        dialog.geometry("720x560")
        dialog.transient(self.root)
        dialog.grab_set()

        try:
            input_devices, output_devices = self.stream_controller.list_audio_devices()
        except Exception as e:
            messagebox.showerror("错误", f"获取设备列表失败：{e}")
            dialog.destroy()
            return

        main = ttk.Frame(dialog, padding=18)
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main, text="设备设置", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        ttk.Label(main, text="选择输入设备（麦克风）和输出设备（播报音箱/耳机）").pack(anchor="w", pady=(4, 16))

        # input
        in_box = ttk.LabelFrame(main, text=" 输入设备 ", padding=12)
        in_box.pack(fill=tk.BOTH, expand=True, pady=(0, 12))

        input_var = tk.StringVar(value="default")
        ttk.Radiobutton(in_box, text="使用系统默认输入设备", value="default", variable=input_var).pack(anchor="w", pady=2)

        for dev in input_devices:
            text = f"设备 {dev['index']}：{dev['name']}"
            ttk.Radiobutton(in_box, text=text, value=str(dev["index"]), variable=input_var).pack(anchor="w", pady=2)

        # output
        out_box = ttk.LabelFrame(main, text=" 输出设备 ", padding=12)
        out_box.pack(fill=tk.BOTH, expand=True, pady=(0, 16))

        output_var = tk.StringVar(value="default")
        ttk.Radiobutton(out_box, text="使用系统默认输出设备", value="default", variable=output_var).pack(anchor="w", pady=2)

        for dev in output_devices:
            text = f"设备 {dev['index']}：{dev['name']}"
            ttk.Radiobutton(out_box, text=text, value=str(dev["index"]), variable=output_var).pack(anchor="w", pady=2)

        btns = ttk.Frame(main)
        btns.pack(fill=tk.X)

        def apply_settings():
            in_choice = input_var.get()
            out_choice = output_var.get()

            in_idx = None if in_choice == "default" else int(in_choice)
            out_idx = None if out_choice == "default" else int(out_choice)

            self.stream_controller.set_devices(in_idx, out_idx)
            self.input_device_index = in_idx
            self.output_device_index = out_idx

            self.input_device_value.configure(text="默认设备" if in_idx is None else f"设备 {in_idx}")
            self.output_device_value.configure(text="默认设备" if out_idx is None else f"设备 {out_idx}")
            self.bottom_status.configure(text="设备设置已更新")
            messagebox.showinfo("成功", "设备设置已应用。")
            dialog.destroy()

        ttk.Button(btns, text="取消", command=dialog.destroy).pack(side=tk.RIGHT)
        ttk.Button(btns, text="应用", command=apply_settings).pack(side=tk.RIGHT, padx=(0, 8))

    def load_demo_content(self):
        self._replace_text(self.recognition_text, "[实时识别中]\n请帮我递止血钳……\n\n[最终识别]\n请帮我递止血钳。")
        self._replace_text(self.reply_text, "[AI 12:00:00]\n已收到指令，我正在确认器械状态，并准备语音播报。")
        self.recognition_status_label.configure(text="识别完成")
        self.reply_status_label.configure(text="已回复")
        self.summary_recog.configure(text="识别完成")
        self.summary_reply.configure(text="已回复")
        self._set_broadcast_state("待机")
        self.bottom_status.configure(text="已填充演示内容")

    # =========================
    # callback handlers
    # =========================
    def on_state_change(self, new_state, data):
        self._ui(self._apply_state_change, new_state, data)

    def _apply_state_change(self, new_state, data):
        self.current_state = new_state
        self.ctrl_state_value.configure(text=self.stream_controller.get_current_state())

        if new_state == "idle":
            # if just finished speaking, show complete
            if self.last_broadcast_state == "播报中":
                self._set_broadcast_state("播报完成")
            else:
                self._set_broadcast_state("待机")
            self._sync_idle_ui()

        elif new_state == "listening":
            self.session_start_time = datetime.now()
            self.state_canvas.itemconfig(self.state_circle, fill="#ef4444", outline="#ef4444")
            self.state_desc.configure(text="正在聆听")
            self.top_state_label.configure(text="录音中", foreground="#dc2626")
            self.mode_value.configure(text="实时语音采集")
            self.main_button.configure(text="🛑 停止对话", state="normal")
            self.language_button.configure(state="normal")
            self.recognition_status_label.configure(text="实时识别中")
            self.summary_recog.configure(text="实时识别中")
            self.bottom_status.configure(text="已开始对话，正在监听麦克风")

        elif new_state == "processing":
            self.state_canvas.itemconfig(self.state_circle, fill="#f59e0b", outline="#f59e0b")
            self.state_desc.configure(text="AI 处理中")
            self.top_state_label.configure(text="处理中", foreground="#d97706")
            self.mode_value.configure(text="识别与回复")
            self.main_button.configure(text="⏳ 处理中", state="disabled")
            self.language_button.configure(state="disabled")
            self.reply_status_label.configure(text="生成中")
            self.summary_reply.configure(text="生成中")
            self.bottom_status.configure(text="已停止录音，正在生成 AI 回复")

        elif new_state == "speaking":
            self.state_canvas.itemconfig(self.state_circle, fill="#7c3aed", outline="#7c3aed")
            self.state_desc.configure(text="正在播报")
            self.top_state_label.configure(text="播报中", foreground="#6d28d9")
            self.mode_value.configure(text="语音播报")
            self.main_button.configure(text="🔊 播报中", state="disabled")
            self.language_button.configure(state="disabled")
            self._set_broadcast_state("播报中")
            self.bottom_status.configure(text="AI 回复已生成，正在语音播报")

        elif new_state == "language_changed":
            # controller may emit this, do not disturb core buttons
            self.bottom_status.configure(text=f"语言已切换：{data.get('language', '')}")

    def on_realtime_transcription(self, text, is_final):
        if is_final:
            return
        self._ui(self._show_partial_transcription, text)

    def _show_partial_transcription(self, text):
        self.recognition_status_label.configure(text="实时识别中")
        self.summary_recog.configure(text="实时识别中")
        self._replace_text(self.recognition_text, f"[实时识别中]\n{text}")

    def on_final_result(self, text):
        self._ui(self._show_final_result, text)

    def _show_final_result(self, text):
        current = self._get_text(self.recognition_text)
        if current.strip():
            final_text = current.rstrip() + f"\n\n[最终识别 {self._timestamp()}]\n{text}\n"
        else:
            final_text = f"[最终识别 {self._timestamp()}]\n{text}\n"
        self._replace_text(self.recognition_text, final_text)
        self.recognition_status_label.configure(text="识别完成")
        self.summary_recog.configure(text="识别完成")

    def on_ai_response(self, response):
        self._ui(self._show_ai_response, response)

    def _show_ai_response(self, response):
        current = self._get_text(self.reply_text)
        chunk = f"[AI {self._timestamp()}]\n{response}\n\n"
        if current.strip():
            self._replace_text(self.reply_text, current.rstrip() + "\n\n" + chunk)
        else:
            self._replace_text(self.reply_text, chunk)
        self.reply_status_label.configure(text="已回复")
        self.summary_reply.configure(text="已回复")

    def on_error(self, error):
        self._ui(self._show_error, error)

    def _show_error(self, error):
        self._append_text(self.reply_text, f"[错误 {self._timestamp()}]\n{error}\n\n")
        self.bottom_status.configure(text=f"错误：{error}")
        self._set_broadcast_state("待机")
        self._sync_idle_ui()

    # =========================
    # status helpers
    # =========================
    def _sync_idle_ui(self):
        self.current_state = "idle"
        self.state_canvas.itemconfig(self.state_circle, fill="#22c55e", outline="#22c55e")
        self.state_desc.configure(text="点击开始对话")
        self.top_state_label.configure(text="系统就绪", foreground="#15803d")
        self.mode_value.configure(text="语音对话")
        self.main_button.configure(text="🎤 开始对话", state="normal")
        self.language_button.configure(state="normal")
        self.ctrl_state_value.configure(text="idle")
        self.bottom_status.configure(text="系统就绪")

    def _set_broadcast_state(self, state_text):
        self.last_broadcast_state = state_text
        self.broadcast_value.configure(text=state_text)
        self.voice_state_label.configure(text=state_text)
        self.top_broadcast_label.configure(text=f"播报：{state_text}")
        if state_text == "播报中":
            self.voice_progress.start(10)
        else:
            self.voice_progress.stop()

    def _poll_state(self):
        try:
            real_state = self.stream_controller.get_current_state()
            # only gentle sync when really different
            if real_state != self.current_state and real_state in {"idle", "listening", "processing", "speaking"}:
                self._apply_state_change(real_state, {"old_state": self.current_state, "new_state": real_state})
        except Exception:
            pass
        self.root.after(200, self._poll_state)

    def _tick_session_time(self):
        if self.session_start_time and self.current_state in {"listening", "processing", "speaking"}:
            delta = datetime.now() - self.session_start_time
            total = int(delta.total_seconds())
            h = total // 3600
            m = (total % 3600) // 60
            s = total % 60
            self.session_value.configure(text=f"{h:02d}:{m:02d}:{s:02d}")
        elif self.current_state == "idle":
            self.session_value.configure(text="00:00:00")
            self.session_start_time = None

        self.root.after(1000, self._tick_session_time)

    def _get_text(self, widget):
        widget.configure(state="normal")
        content = widget.get("1.0", tk.END).strip()
        widget.configure(state="disabled")
        return content


if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalRobotStreamUI(root)
    root.mainloop()
