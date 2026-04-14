#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Patched audio_stream.py for the local Whisper voice project.

Key fixes
- Fix stop order: close stream first, then wait recording thread to exit
- Avoid clearing audio buffer before recording thread fully stops
- Make language mapping compatible with StreamController values: zh / en / yue
- Add more debug logs for duration and volume
"""

import pyaudio
import numpy as np
import threading
import whisper


class AudioStreamProcessor:
    def __init__(
        self,
        server_host=None,
        server_port=None,
        language="zh",
        input_device_index=None,
        output_device_index=None,
    ):
        self.language = language
        self.input_device_index = input_device_index
        self.output_device_index = output_device_index

        self.CHUNK = 2048
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000

        try:
            self.p = pyaudio.PyAudio()
            self._pyaudio_initialized = True
        except Exception as e:
            print(f"❌ PyAudio初始化失败: {e}")
            self.p = None
            self._pyaudio_initialized = False

        self.stream = None
        self.is_streaming = False
        self.audio_data = []

        self._lock = threading.Lock()
        self._recording_thread = None

        self.on_transcription = None
        self.on_final_transcription = None
        self.on_error = None

        self.whisper_model = None
        self._load_whisper_model()

        print("✅ 本地Whisper音频流处理器初始化完成")

    def _load_whisper_model(self):
        try:
            print("🔄 加载Whisper模型...")
            self.whisper_model = whisper.load_model("base")
            print("✅ Whisper模型加载完成")
        except Exception as e:
            print(f"❌ Whisper模型加载失败: {e}")
            if self.on_error:
                self.on_error(f"模型加载失败: {e}")

    def set_transcription_callback(self, callback):
        self.on_transcription = callback

    def set_final_callback(self, callback):
        self.on_final_transcription = callback

    def set_error_callback(self, callback):
        self.on_error = callback

    def list_audio_devices(self):
        if not self._pyaudio_initialized:
            print("❌ PyAudio未初始化")
            return [], []

        device_count = self.p.get_device_count()
        input_devices = []
        output_devices = []

        for i in range(device_count):
            try:
                device_info = self.p.get_device_info_by_index(i)
                device_name = device_info["name"]
                max_input_channels = device_info["maxInputChannels"]
                max_output_channels = device_info["maxOutputChannels"]

                print(f"设备 {i}: {device_name}")
                print(f"  - 最大输入声道: {max_input_channels}")
                print(f"  - 最大输出声道: {max_output_channels}")

                if max_input_channels > 0:
                    input_devices.append({"index": i, "name": device_name})
                    print("  - [可用于录音]")

                if max_output_channels > 0:
                    output_devices.append({"index": i, "name": device_name})
                    print("  - [可用于播放]")
                print()
            except Exception as e:
                print(f"⚠️ 获取设备{i}信息失败: {e}")

        return input_devices, output_devices

    def set_input_device(self, device_index):
        if not self._pyaudio_initialized:
            return False

        try:
            device_info = self.p.get_device_info_by_index(device_index)
            if device_info["maxInputChannels"] > 0:
                with self._lock:
                    self.input_device_index = device_index
                print(f"录音设备已设置为: {device_info['name']}")
                return True
            print(f"错误: 设备 {device_index} 不支持录音")
            return False
        except Exception as e:
            print(f"设置录音设备失败: {e}")
            return False

    def set_output_device(self, device_index):
        if not self._pyaudio_initialized:
            return False

        try:
            device_info = self.p.get_device_info_by_index(device_index)
            if device_info["maxOutputChannels"] > 0:
                with self._lock:
                    self.output_device_index = device_index
                print(f"播放设备已设置为: {device_info['name']}")
                return True
            print(f"错误: 设备 {device_index} 不支持播放")
            return False
        except Exception as e:
            print(f"设置播放设备失败: {e}")
            return False

    def start_streaming(self):
        with self._lock:
            if self.is_streaming:
                print("音频流已经在运行中")
                return False

            if not self._pyaudio_initialized:
                print("❌ PyAudio未初始化")
                if self.on_error:
                    self.on_error("PyAudio未初始化")
                return False

            if not self.whisper_model:
                print("❌ Whisper模型未加载")
                if self.on_error:
                    self.on_error("Whisper模型未加载")
                return False

        try:
            stream_kwargs = {
                "format": self.FORMAT,
                "channels": self.CHANNELS,
                "rate": self.RATE,
                "input": True,
                "frames_per_buffer": self.CHUNK,
            }

            if self.input_device_index is not None:
                stream_kwargs["input_device_index"] = self.input_device_index
                print(f"🎤 使用指定设备: {self.input_device_index}")
                device_info = self.p.get_device_info_by_index(self.input_device_index)
                print(f"📱 设备信息: {device_info['name']}")
                print(f"   - 最大输入声道: {device_info['maxInputChannels']}")
                print(f"   - 默认采样率: {device_info['defaultSampleRate']}")
                if device_info["maxInputChannels"] == 0:
                    if self.on_error:
                        self.on_error("选择的设备不支持录音")
                    return False
            else:
                print("🎤 使用系统默认录音设备")

            print(f"🔧 音频流参数: {stream_kwargs}")
            self.stream = self.p.open(**stream_kwargs)

            print("🧪 测试音频流可用性...")
            test_chunk = self.stream.read(self.CHUNK, exception_on_overflow=False)
            print(f"✅ 测试成功，读取到 {len(test_chunk)} 字节数据")

            with self._lock:
                self.audio_data = []
                self.is_streaming = True

            print("🎤 开始实时音频流...")
            self._recording_thread = threading.Thread(target=self._start_recording, daemon=True)
            self._recording_thread.start()
            return True

        except Exception as e:
            print(f"❌ 启动音频流失败: {e}")
            print(f"   - 错误类型: {type(e).__name__}")
            print("   - 可能原因: 设备占用、权限不足或参数不兼容")
            with self._lock:
                self.is_streaming = False
            if self.on_error:
                self.on_error(f"启动失败: {e}")
            return False

    def _start_recording(self):
        chunk_count = 0
        print("🔄 开始录音...")
        print(f"🎤 录音参数: CHUNK={self.CHUNK}, RATE={self.RATE}, 设备={self.input_device_index}")

        try:
            while True:
                with self._lock:
                    running = self.is_streaming
                    current_stream = self.stream

                if not running or current_stream is None:
                    break

                try:
                    audio_chunk = current_stream.read(self.CHUNK, exception_on_overflow=False)
                    if not audio_chunk:
                        continue

                    chunk_count += 1
                    with self._lock:
                        if self.is_streaming:
                            self.audio_data.append(audio_chunk)

                    if chunk_count % 50 == 0:
                        with self._lock:
                            total_blocks = len(self.audio_data)
                        print(f"📊 已录制 {chunk_count} 个音频块，总数据: {total_blocks}")

                    if self.on_transcription:
                        self.on_transcription("正在录音...", False)

                except Exception as e:
                    with self._lock:
                        still_running = self.is_streaming
                    if still_running:
                        print(f"❌ 录音数据读取错误: {e}")
                        print(f"   - 错误类型: {type(e).__name__}")
                        print(f"   - 已读取块数: {chunk_count}")
                        if self.on_error:
                            self.on_error(f"录音读取错误: {e}")
                    break

        except Exception as e:
            print(f"❌ 录音过程错误: {e}")
            print(f"   - 错误类型: {type(e).__name__}")
            if self.on_error:
                self.on_error(f"录音错误: {e}")
        finally:
            with self._lock:
                final_blocks = len(self.audio_data)
            print(f"🔄 录音线程结束，共录制 {chunk_count} 个音频块，缓存中 {final_blocks} 个音频块")

    def stop_streaming(self):
        with self._lock:
            if not self.is_streaming:
                print("音频流未在运行")
                return True

            print("🛑 停止音频流...")
            self.is_streaming = False
            current_stream = self.stream
            self.stream = None
            thread = self._recording_thread

        try:
            if current_stream is not None:
                try:
                    current_stream.stop_stream()
                except Exception as e:
                    print(f"⚠️ stop_stream 出错: {e}")
                try:
                    current_stream.close()
                except Exception as e:
                    print(f"⚠️ close_stream 出错: {e}")

            if thread and thread.is_alive():
                thread.join(timeout=5.0)
                if thread.is_alive():
                    print("⚠️ 录音线程在 5 秒后仍未退出，但继续处理当前已录制数据")

            with self._lock:
                audio_data_copy = list(self.audio_data)
                self.audio_data = []
                total_blocks = len(audio_data_copy)

            print(f"📦 停止后拿到 {total_blocks} 个音频块用于识别")

            if total_blocks > 0:
                print("🔄 开始语音识别...")
                threading.Thread(
                    target=self._process_audio_data,
                    args=(audio_data_copy,),
                    daemon=True,
                ).start()
            else:
                print("⚠️ 未检测到录音数据")
                if self.on_error:
                    self.on_error("未检测到录音数据")

            print("音频流已停止")
            return True

        except Exception as e:
            print(f"停止音频流失败: {e}")
            if self.on_error:
                self.on_error(f"停止失败: {e}")
            return False

    def _process_audio_data(self, audio_data):
        try:
            audio_bytes = b"".join(audio_data)
            if len(audio_bytes) == 0:
                print("⚠️ 音频数据为空")
                if self.on_error:
                    self.on_error("音频数据为空")
                return

            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            duration = len(audio_np) / float(self.RATE)
            peak = float(np.max(np.abs(audio_np))) if len(audio_np) else 0.0
            rms = float(np.sqrt(np.mean(np.square(audio_np)))) if len(audio_np) else 0.0
            print(f"🎧 音频时长: {duration:.2f} 秒 | 峰值: {peak:.4f} | RMS: {rms:.4f}")

            if duration < 0.5:
                print("⚠️ 音频时长过短")
                if self.on_error:
                    self.on_error("音频时长过短，请说话时间长一些")
                return

            if peak < 0.01:
                print("⚠️ 音量过小，几乎没有人声")
                if self.on_error:
                    self.on_error("音量过小，请检查麦克风或说大声一点")
                return

            print("🔄 正在进行语音识别...")
            options = {
                "language": self._map_language(),
                "task": "transcribe",
            }
            result = self.whisper_model.transcribe(audio_np, **options)
            text = result.get("text", "").strip()

            if text:
                print(f"📝 识别结果: {text}")
                if self.on_final_transcription:
                    self.on_final_transcription(text)
            else:
                print("⚠️ 未识别到有效语音")
                if self.on_error:
                    self.on_error("未识别到有效语音")

        except Exception as e:
            print(f"语音识别错误: {e}")
            if self.on_error:
                self.on_error(f"识别错误: {e}")

    def _map_language(self):
        language_map = {
            "粤语": "zh",
            "普通话": "zh",
            "英语": "en",
            "zh": "zh",
            "en": "en",
            "yue": "zh",
        }
        return language_map.get(self.language, "zh")

    def set_language(self, language):
        with self._lock:
            self.language = language
        print(f"语言已设置为: {language}")

    def __del__(self):
        try:
            self.stop_streaming()
            if getattr(self, "_pyaudio_initialized", False) and getattr(self, "p", None):
                self.p.terminate()
                self._pyaudio_initialized = False
        except Exception as e:
            print(f"⚠️ 清理资源时出错: {e}")
