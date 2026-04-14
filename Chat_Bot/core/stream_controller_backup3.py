import re
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher
from typing import Callable, Optional

from core.audio_stream import AudioStreamProcessor
from core.chat import ChatBot
from core.tts import TextToSpeech
from ui.components.audio_player import AudioPlayer


class StreamController:
    """
    流式控制器（关键词版）
    功能：
    1. 从识别文本中提取器械关键词
    2. 将识别到的关键词保存到 txt 文件
    3. 默认不再依赖 AI 接口，避免 403 余额不足导致流程中断
    """

    def __init__(
        self,
        server_host="localhost",
        server_port=9090,
        input_device_index=None,
        output_device_index=None,
    ):
        self.audio_stream = AudioStreamProcessor(
            server_host=server_host,
            server_port=server_port,
            language="zh",
            input_device_index=input_device_index,
            output_device_index=output_device_index,
        )
        self.chat_bot = ChatBot()
        self.tts = TextToSpeech()
        self.audio_player = AudioPlayer(output_device_index=output_device_index)

        self.languages = {
            "粤语": {"whisper": "yue", "tts": "zh-HK-HiuGaaiNeural"},
            "普通话": {"whisper": "zh", "tts": "zh-CN-XiaoxiaoNeural"},
            "英语": {"whisper": "en", "tts": "en-US-JennyNeural"},
        }
        self.current_language = "粤语"

        # ===== 关键词模式 =====
        self.keyword_only_mode = True

        # 关键词与常见误识别写法
        self.keyword_patterns = {
            "棉球": ["棉球", "棉花球"],
            "镊子": ["镊子"],
            "剪刀": ["剪刀", "剪子", "手术剪", "组织剪"],
            "止血带": ["止血带", "直血带", "支血带", "只血带", "纸血带"],
            "纱布": ["纱布", "沙布", "纱步"],
            "注射器": ["注射器", "针筒", "针管", "注射机"],
            "停止": ["停止", "停下", "暂停", "终止", "停"],
        }

        # 录入命令里常见的无关词
        self.noise_phrases = [
            "给我", "帮我", "递给我", "递一下", "拿给我", "拿一下", "帮忙拿",
            "请", "请把", "把", "一下", "一个", "这个", "那个", "我要", "需要"
        ]

        self.conversation_state = "idle"
        self.current_transcription = ""

        self.on_state_change: Optional[Callable] = None
        self.on_transcription_update: Optional[Callable] = None
        self.on_final_result: Optional[Callable] = None
        self.on_ai_response: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
        self.on_keyword_result: Optional[Callable] = None

        self.system_prompt = ""
        self._load_system_prompt()
        self._setup_audio_callbacks()

        # txt 保存路径
        self.keyword_log_path = Path("logs") / "recognized_keywords.txt"
        self.keyword_log_path.parent.mkdir(parents=True, exist_ok=True)

        print("🎯 流式控制器初始化完成（关键词版）")

    def _load_system_prompt(self):
        try:
            with open("configs/system_prompt.txt", "r", encoding="utf-8") as f:
                self.system_prompt = f.read()
        except Exception as e:
            print(f"加载系统提示词失败: {e}")
            self.system_prompt = "你是一个医疗机器人助手。"

    def _setup_audio_callbacks(self):
        self.audio_stream.set_transcription_callback(self._on_transcription_update)
        self.audio_stream.set_final_callback(self._on_final_transcription)
        self.audio_stream.set_error_callback(self._on_audio_error)

    def set_language(self, language: str):
        if language in self.languages:
            self.current_language = language
            whisper_lang = self.languages[language]["whisper"]
            self.audio_stream.language = whisper_lang
            print(f"语言已切换为: {language}")

            if self.on_state_change:
                self.on_state_change("language_changed", {"language": language})

    def set_devices(self, input_device_index: Optional[int], output_device_index: Optional[int]):
        if input_device_index is not None:
            self.audio_stream.set_input_device(input_device_index)

        if output_device_index is not None:
            self.audio_player.set_output_device(output_device_index)

    def _normalize_text(self, text: str) -> str:
        text = text.strip()
        text = re.sub(r"[，。！？、；：,.!?;:\s]+", "", text)
        return text

    def _remove_noise_phrases(self, text: str) -> str:
        result = text
        for phrase in self.noise_phrases:
            result = result.replace(phrase, "")
        return result

    def _similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()

    def extract_keywords(self, text: str):
        normalized = self._normalize_text(text)
        core_text = self._remove_noise_phrases(normalized)

        matched = []

        # 1. 先做精确匹配
        for canonical, variants in self.keyword_patterns.items():
            for variant in variants:
                if variant in normalized or variant in core_text:
                    matched.append(canonical)
                    break

        # 2. 如果没匹配到，再做模糊匹配
        if not matched and core_text:
            best_keyword = None
            best_score = 0.0

            for canonical, variants in self.keyword_patterns.items():
                candidates = [canonical] + list(variants)
                for cand in candidates:
                    score = self._similarity(core_text, cand)
                    if score > best_score:
                        best_score = score
                        best_keyword = canonical

            # 阈值可按需要调高/调低
            if best_keyword is not None and best_score >= 0.55:
                matched.append(best_keyword)
                print(f"🧠 模糊匹配命中: {core_text} -> {best_keyword} (score={best_score:.2f})")

        # 去重保持顺序
        result = []
        seen = set()
        for item in matched:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result

    def save_keywords_to_txt(self, raw_text: str, keywords):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] 原文: {raw_text} | 关键词: {', '.join(keywords) if keywords else '无'}\n"
        with open(self.keyword_log_path, "a", encoding="utf-8") as f:
            f.write(line)
        print(f"💾 已写入关键词文件: {self.keyword_log_path}")

    def _handle_keywords(self, text: str, keywords):
        print(f"🎯 提取到关键词: {keywords}")

        # 每次都写入 txt
        self.save_keywords_to_txt(text, keywords)

        if self.on_keyword_result:
            self.on_keyword_result({
                "text": text,
                "keywords": keywords
            })

        if "停止" in keywords:
            print("🛑 检测到停止指令")
            if self.on_ai_response:
                self.on_ai_response("已识别到停止指令。")
            self._update_state("idle")
            return True

        if keywords:
            reply = f"已提取关键词：{', '.join(keywords)}"
            if self.on_ai_response:
                self.on_ai_response(reply)
            self._update_state("speaking")
            self._speak_response(reply)
            return True

        return False

    def start_conversation(self):
        if self.conversation_state != "idle":
            print("⚠️ 对话已在进行中")
            return False

        try:
            self._update_state("listening")
            self.current_transcription = ""

            self.audio_stream.start_streaming()

            print("🎤 开始实时对话...")
            return True

        except Exception as e:
            print(f"❌ 启动对话失败: {e}")
            self._update_state("idle")
            if self.on_error:
                self.on_error(f"启动对话失败: {e}")
            return False

    def stop_conversation(self):
        if self.conversation_state != "listening":
            print("⚠️ 当前未在聆听状态")
            return False

        try:
            self.audio_stream.stop_streaming()

            if not self.current_transcription.strip():
                print("⚠️ 未检测到有效语音")
                self._update_state("idle")
                if self.on_error:
                    self.on_error("未检测到有效语音")

            print("🛑 对话已停止")
            return True

        except Exception as e:
            print(f"❌ 停止对话失败: {e}")
            self._update_state("idle")
            if self.on_error:
                self.on_error(f"停止对话失败: {e}")
            return False

    def _on_transcription_update(self, text: str, is_final: bool = False):
        self.current_transcription = text

        if self.on_transcription_update:
            self.on_transcription_update(text, is_final)

    def _on_final_transcription(self, text: str):
        print(f"📝 最终识别结果: {text}")
        if text.strip():
            self._process_final_text(text.strip())

    def _process_final_text(self, text: str):
        try:
            self._update_state("processing")

            if self.on_final_result:
                self.on_final_result(text)

            keywords = self.extract_keywords(text)
            handled = self._handle_keywords(text, keywords)
            if handled:
                return

            # 关键词模式：没识别到关键词也不再走 AI，避免 403
            if self.keyword_only_mode:
                msg = "未识别到目标关键词。"
                if self.on_ai_response:
                    self.on_ai_response(msg)
                self._update_state("idle")
                return

            print(f"🤖 未提取到关键词，发送给AI: {text}")
            self.chat_bot.chat_with_ai(
                text,
                self.system_prompt,
                callback=self._on_ai_response_received,
            )

        except Exception as e:
            print(f"❌ 处理识别文本失败: {e}")
            self._update_state("idle")
            if self.on_error:
                self.on_error(f"处理失败: {e}")

    def _on_ai_response_received(self, success: bool, response: str = None, error: str = None):
        if success and response:
            print(f"💬 AI响应: {response}")

            if self.on_ai_response:
                self.on_ai_response(response)

            self._update_state("speaking")
            self._speak_response(response)

        else:
            print(f"❌ AI响应失败: {error}")
            self._update_state("idle")
            if self.on_error:
                self.on_error(f"AI响应失败: {error}")

    def _speak_response(self, text: str):
        if self.conversation_state != "speaking":
            print(f"⚠️ 当前状态不是speaking，跳过TTS: {self.conversation_state}")
            return

        try:
            tts_voice = self.languages[self.current_language]["tts"]

            print("🔊 开始语音合成...")

            self.tts.set_audio_processor(self.audio_player)

            self.tts.text_to_speech(
                text,
                tts_voice,
                callback=self._on_tts_complete,
            )

        except Exception as e:
            print(f"❌ 语音合成失败: {e}")
            self._update_state("idle")
            if self.on_error:
                self.on_error(f"语音合成失败: {e}")

    def _on_tts_complete(self, success: bool, error: str = None):
        if success:
            print("✅ 语音播报完成")
        else:
            print(f"❌ 语音播报失败: {error}")
            if self.on_error:
                self.on_error(f"语音播报失败: {error}")

        self._update_state("idle")

    def _on_audio_error(self, error: str):
        print(f"❌ 音频流错误: {error}")
        self._update_state("idle")
        if self.on_error:
            self.on_error(f"音频流错误: {error}")

    def _update_state(self, new_state: str):
        if self.conversation_state != new_state:
            old_state = self.conversation_state
            self.conversation_state = new_state
            print(f"🔄 状态变更: {old_state} → {new_state}")

            if self.on_state_change:
                self.on_state_change(new_state, {
                    "old_state": old_state,
                    "new_state": new_state,
                })

    def clear_conversation_history(self):
        self.chat_bot.clear_history()
        print("🗑️ 对话历史已清除")

    def get_current_state(self) -> str:
        return self.conversation_state

    def list_audio_devices(self):
        return self.audio_stream.list_audio_devices()

    def set_state_change_callback(self, callback: Callable):
        self.on_state_change = callback

    def set_transcription_callback(self, callback: Callable):
        self.on_transcription_update = callback

    def set_final_result_callback(self, callback: Callable):
        self.on_final_result = callback

    def set_ai_response_callback(self, callback: Callable):
        self.on_ai_response = callback

    def set_error_callback(self, callback: Callable):
        self.on_error = callback

    def set_keyword_result_callback(self, callback: Callable):
        self.on_keyword_result = callback
