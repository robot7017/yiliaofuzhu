import re
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher
from typing import Callable, Optional

from core.audio_stream import AudioStreamProcessor
from core.chat import ChatBot
from core.tts import TextToSpeech
from ui.components.audio_player import AudioPlayer

try:
    from pypinyin import lazy_pinyin
    HAS_PYPINYIN = True
except Exception:
    HAS_PYPINYIN = False
    def lazy_pinyin(text):
        return list(text)


class StreamController:
    """
    流式控制器（拼音关键词版）
    目标：
    1. 只匹配固定关键词
    2. 先做文字匹配，再做拼音匹配
    3. 将结果保存到 txt 文件
    4. 默认不再调用 AI，避免 403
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

        # 只做关键词模式
        self.keyword_only_mode = True

        # 固定词表：只允许匹配这些内容
        self.keyword_patterns = {
            "棉球": ["棉球", "棉花球"],
            "镊子": ["镊子", "聂子", "捏子", "面子"],
            "剪刀": ["剪刀", "剪子", "手术剪", "组织剪", "简刀"],
            "止血带": ["止血带", "直血带", "直雪带", "止雪带", "支血带", "只血带", "纸血带"],
            "纱布": ["纱布", "沙布", "纱步"],
            "注射器": ["注射器", "针筒", "针管", "注射机"],
            "停止": ["停止", "停下", "暂停", "终止", "停"],
        }

        # 常见无关词
        self.noise_phrases = [
            "给我", "帮我", "递给我", "拿给我", "请给我", "请把", "请", "帮忙",
            "递一下", "拿一下", "一下", "一个", "这个", "那个", "我要", "需要",
            "把", "和", "跟", "还有", "再来", "一下子"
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

        self.keyword_log_path = Path("logs") / "recognized_keywords.txt"
        self.keyword_log_path.parent.mkdir(parents=True, exist_ok=True)

        print("🎯 流式控制器初始化完成（拼音关键词版）")
        if HAS_PYPINYIN:
            print("✅ pypinyin 已启用：将使用拼音辅助匹配")
        else:
            print("⚠️ 未安装 pypinyin：当前只能用文字匹配，建议安装后效果更好")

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

    def _to_pinyin(self, text: str) -> str:
        return "".join(lazy_pinyin(text))

    def _similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()

    def _make_windows(self, text: str, min_size=1, max_size=4):
        windows = []
        n = len(text)
        for size in range(min_size, max_size + 1):
            if n < size:
                continue
            for i in range(0, n - size + 1):
                windows.append(text[i:i + size])
        return windows

    def extract_keywords(self, text: str):
        normalized = self._normalize_text(text)
        core_text = self._remove_noise_phrases(normalized)
        full_pinyin = self._to_pinyin(normalized)
        core_pinyin = self._to_pinyin(core_text)

        matched = []

        # 1. 先做文字精确包含
        for canonical, variants in self.keyword_patterns.items():
            candidates = [canonical] + list(variants)
            for cand in candidates:
                if cand in normalized or cand in core_text:
                    matched.append(canonical)
                    break

        # 2. 再做拼音包含
        for canonical, variants in self.keyword_patterns.items():
            if canonical in matched:
                continue
            candidates = [canonical] + list(variants)
            for cand in candidates:
                cand_py = self._to_pinyin(cand)
                if cand_py and (cand_py in full_pinyin or cand_py in core_pinyin):
                    matched.append(canonical)
                    print(f"🔤 拼音包含命中: {cand_py} -> {canonical}")
                    break

        # 3. 最后做拼音模糊匹配，只在还没命中时才做
        if core_text:
            windows = self._make_windows(core_text, 1, 4)
            pinyin_windows = [(w, self._to_pinyin(w)) for w in windows if w]

            for canonical, variants in self.keyword_patterns.items():
                if canonical in matched:
                    continue

                best_score = 0.0
                best_variant = ""
                best_window = ""

                candidates = [canonical] + list(variants)
                for cand in candidates:
                    cand_py = self._to_pinyin(cand)
                    for window_text, window_py in pinyin_windows:
                        score = self._similarity(window_py, cand_py)
                        if score > best_score:
                            best_score = score
                            best_variant = cand
                            best_window = window_text

                # 阈值：二字词稍高，三字词稍低
                threshold = 0.74 if len(canonical) <= 2 else 0.64
                if best_score >= threshold:
                    matched.append(canonical)
                    print(f"🧠 拼音模糊命中: {best_window} -> {canonical} (variant={best_variant}, score={best_score:.2f})")

        # 去重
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
        self.save_keywords_to_txt(text, keywords)

        if self.on_keyword_result:
            self.on_keyword_result({
                "text": text,
                "keywords": keywords
            })

        if "停止" in keywords:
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
            self.tts.text_to_speech(text, tts_voice, callback=self._on_tts_complete)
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
