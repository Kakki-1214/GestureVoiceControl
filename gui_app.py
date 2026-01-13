"""
Voice Controller GUI Application

CustomTkinterを使用したモダンなGUIアプリケーション。
カメラプレビュー、ジェスチャー検知、音声認識を統合。
"""

import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import numpy as np
import threading
import queue
import time
import os
import yaml
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable
import speech_recognition as sr

# YOLOモデル（遅延ロード）
_yolo_model = None


def get_yolo_model():
    """YOLOモデルを遅延ロード"""
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        model_path = os.path.join(os.path.dirname(__file__), 'yolov8n-pose.pt')
        _yolo_model = YOLO(model_path)
    return _yolo_model


@dataclass
class AppSettings:
    """アプリケーション設定（スレッドセーフ）"""
    gesture_enabled: bool = True
    model_type: str = "dl"
    sensitivity: int = 50
    cache_duration: int = 15
    wake_duration: float = 10.0
    noise_reduction: bool = True
    energy_threshold: float = 0.004
    raise_start_threshold: float = 0.6
    raise_stop_threshold: float = 0.4

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, **kwargs):
        """設定を更新"""
        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def get(self, key, default=None):
        """設定を取得"""
        with self._lock:
            return getattr(self, key, default)


class CameraThread(threading.Thread):
    """カメラキャプチャとジェスチャー検知スレッド"""

    def __init__(self, settings: AppSettings, frame_queue: queue.Queue,
                 status_callback: Optional[Callable] = None):
        super().__init__(daemon=True)
        self.settings = settings
        self.frame_queue = frame_queue
        self.status_callback = status_callback
        self.running = True
        self.paused = False

        # ジェスチャー検知状態
        self.raise_history = deque(maxlen=7)
        self.hand_is_raised_state = False
        self.wake_expiry_time = 0.0

    def run(self):
        """スレッドのメイン処理"""
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        except Exception:
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        model = None

        while self.running:
            if self.paused:
                time.sleep(0.1)
                continue

            success, frame = cap.read()
            if not success:
                time.sleep(0.01)
                continue

            # ジェスチャー検知が有効な場合
            if self.settings.get('gesture_enabled', True):
                if model is None:
                    try:
                        model = get_yolo_model()
                    except Exception as e:
                        self._update_status(f"YOLOロードエラー: {e}")
                        model = None

                if model is not None:
                    frame, is_active = self._process_gesture(frame, model)
            else:
                is_active = False

            # フレームをキューに送信
            try:
                # 古いフレームを破棄
                while not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        break
                self.frame_queue.put_nowait((frame, is_active))
            except queue.Full:
                pass

            time.sleep(0.03)  # ~30 FPS

        cap.release()

    def _process_gesture(self, frame, model):
        """ジェスチャーを検知"""
        results = model(frame, stream=False, verbose=False)

        hand_is_raised_frame = False

        for r in results:
            keypoints = r.keypoints.xy
            if keypoints.numel() > 0:
                for person_kps in keypoints:
                    try:
                        nose = person_kps[0]
                        l_sh = person_kps[5]
                        r_sh = person_kps[6]
                        l_wr = person_kps[9]
                        r_wr = person_kps[10]
                    except Exception:
                        continue

                    img_height, img_width = frame.shape[:2]

                    def valid(kp):
                        return (kp[0] > 0) and (kp[1] > 0)

                    shoulders = []
                    if valid(l_sh):
                        shoulders.append(l_sh[1])
                    if valid(r_sh):
                        shoulders.append(r_sh[1])
                    shoulder_y = min(shoulders) if shoulders else None

                    nose_y = nose[1] if valid(nose) else None
                    margin = img_height * 0.05

                    left_raised = False
                    right_raised = False

                    if valid(l_wr):
                        if shoulder_y is not None and l_wr[1] < shoulder_y - margin:
                            left_raised = True
                        elif nose_y is not None and l_wr[1] < nose_y + margin:
                            left_raised = True

                    if valid(r_wr):
                        if shoulder_y is not None and r_wr[1] < shoulder_y - margin:
                            right_raised = True
                        elif nose_y is not None and r_wr[1] < nose_y + margin:
                            right_raised = True

                    if left_raised or right_raised:
                        hand_is_raised_frame = True
                        break

            frame = r.plot()

        # ヒステリシス判定
        self.raise_history.append(1 if hand_is_raised_frame else 0)
        avg = sum(self.raise_history) / len(self.raise_history)

        raise_start = self.settings.get('raise_start_threshold', 0.6)
        raise_stop = self.settings.get('raise_stop_threshold', 0.4)

        if not self.hand_is_raised_state and avg >= raise_start:
            self.hand_is_raised_state = True
        elif self.hand_is_raised_state and avg <= raise_stop:
            self.hand_is_raised_state = False

        current_time = time.time()
        wake_duration = self.settings.get('wake_duration', 10.0)

        if self.hand_is_raised_state:
            self.wake_expiry_time = current_time + wake_duration

        is_active = current_time < self.wake_expiry_time
        remaining = max(0, int(self.wake_expiry_time - current_time))

        # ステータス表示をフレームに描画
        if is_active:
            status_text = f"Active ({remaining}s)"
            color = (0, 255, 0)
        else:
            status_text = "Standby"
            color = (128, 128, 128)

        cv2.putText(frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        return frame, is_active

    def _update_status(self, message: str):
        """ステータスを更新"""
        if self.status_callback:
            self.status_callback(message)

    def stop(self):
        """スレッドを停止"""
        self.running = False

    def pause(self):
        """一時停止"""
        self.paused = True

    def resume(self):
        """再開"""
        self.paused = False


class AudioThread(threading.Thread):
    """音声認識スレッド"""

    def __init__(self, settings: AppSettings,
                 command_callback: Optional[Callable] = None,
                 status_callback: Optional[Callable] = None):
        super().__init__(daemon=True)
        self.settings = settings
        self.command_callback = command_callback
        self.status_callback = status_callback
        self.running = True
        self.is_active = False

        # 話者認識
        self.speaker_recognizer = None
        self.last_verified_time = 0

    def run(self):
        """スレッドのメイン処理"""
        recognizer = sr.Recognizer()
        microphone = sr.Microphone()

        with microphone as source:
            recognizer.adjust_for_ambient_noise(source)

        self._update_status("音声認識を開始しました")

        # 話者認識を初期化
        self._init_speaker_recognizer()

        def audio_callback(recognizer_instance, audio):
            if not self.running:
                return
            if not self.is_active:
                return
            self._process_audio(recognizer_instance, audio)

        stop_listening = recognizer.listen_in_background(
            microphone, audio_callback, phrase_time_limit=3
        )

        while self.running:
            time.sleep(0.1)

        stop_listening(wait_for_stop=False)

    def _init_speaker_recognizer(self):
        """話者認識を初期化"""
        try:
            from services.speaker_recognition import create_recognizer
            # 簡易的な設定を作成
            config = {
                'speaker_recognition': {
                    'type': self.settings.get('model_type', 'dl'),
                    'confidence_threshold': self.settings.get('sensitivity', 50) / 100.0
                }
            }
            self.speaker_recognizer = create_recognizer(config)
            self._update_status(f"話者認識モデル: {self.settings.get('model_type', 'dl').upper()}")
        except Exception as e:
            self._update_status(f"話者認識の初期化に失敗: {e}")
            self.speaker_recognizer = None

    def _process_audio(self, recognizer, audio):
        """音声を処理"""
        try:
            # 音声エネルギーチェック
            raw_data = audio.get_raw_data(convert_rate=16000, convert_width=2)
            audio_np = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
            rms = np.sqrt(np.mean(audio_np**2))

            threshold = self.settings.get('energy_threshold', 0.004)
            if rms < threshold:
                return

            self._update_status("音声を処理中...")

            # 話者認識
            if self.speaker_recognizer:
                cache_duration = self.settings.get('cache_duration', 15)
                if time.time() - self.last_verified_time > cache_duration:
                    result = self.speaker_recognizer.recognize(audio)
                    if not result.is_registered:
                        self._update_status(f"未登録の話者 (確信度: {result.confidence:.2f})")
                        return
                    self.last_verified_time = time.time()
                    self._update_status(f"話者認証OK (確信度: {result.confidence:.2f})")

            # Google音声認識
            try:
                command = recognizer.recognize_google(audio, language="ja-JP")
                self._update_status(f"認識: {command}")
                if self.command_callback:
                    self.command_callback(command)
            except sr.UnknownValueError:
                self._update_status("音声を認識できませんでした")
            except sr.RequestError as e:
                self._update_status(f"Google API エラー: {e}")

        except Exception as e:
            self._update_status(f"音声処理エラー: {e}")

    def _update_status(self, message: str):
        """ステータスを更新"""
        if self.status_callback:
            self.status_callback(message)

    def set_active(self, active: bool):
        """アクティブ状態を設定"""
        self.is_active = active

    def reload_model(self):
        """モデルを再ロード"""
        self._init_speaker_recognizer()

    def stop(self):
        """スレッドを停止"""
        self.running = False


class VoiceControllerApp(ctk.CTk):
    """メインアプリケーション"""

    def __init__(self):
        super().__init__()

        # ウィンドウ設定
        self.title("Voice Controller")
        self.geometry("1200x750")
        self.minsize(1000, 600)

        # テーマ設定
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # 設定
        self.settings = AppSettings()
        self._load_config()

        # キュー
        self.frame_queue = queue.Queue(maxsize=2)

        # スレッド
        self.camera_thread = None
        self.audio_thread = None

        # UI構築
        self._create_layout()

        # スレッド開始
        self._start_threads()

        # フレーム更新開始
        self._update_frame()

        # 終了時のクリーンアップ
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _load_config(self):
        """config.yamlから設定を読み込み"""
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            sr_config = config.get('speaker_recognition', {})
            self.settings.update(
                model_type=sr_config.get('type', 'dl'),
                cache_duration=sr_config.get('verification_cache_duration', 15),
                energy_threshold=sr_config.get('energy_threshold', 0.004),
                sensitivity=int(sr_config.get('confidence_threshold', 0.5) * 100)
            )

            wake_config = config.get('wake', {})
            self.settings.update(
                wake_duration=wake_config.get('duration', 10.0)
            )

            gesture_config = config.get('gesture', {})
            self.settings.update(
                raise_start_threshold=gesture_config.get('raise_start_threshold', 0.6),
                raise_stop_threshold=gesture_config.get('raise_stop_threshold', 0.4)
            )
        except Exception as e:
            print(f"設定ファイルの読み込みエラー: {e}")

    def _create_layout(self):
        """レイアウトを作成"""
        # グリッド設定
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # 左側: カメラプレビュー
        self._create_camera_panel()

        # 右側: 設定パネル
        self._create_settings_panel()

        # 下部: ステータスバー
        self._create_status_bar()

    def _create_camera_panel(self):
        """カメラプレビューパネル"""
        self.camera_frame = ctk.CTkFrame(self, corner_radius=10)
        self.camera_frame.grid(row=0, column=0, padx=(20, 10), pady=(20, 10), sticky="nsew")
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(1, weight=1)

        # ヘッダー
        header = ctk.CTkFrame(self.camera_frame, fg_color="transparent")
        header.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="ew")

        title = ctk.CTkLabel(
            header, text="カメラプレビュー",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title.pack(side="left")

        # ステータスインジケーター
        self.active_indicator = ctk.CTkLabel(
            header, text="● Standby",
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.active_indicator.pack(side="right")

        # カメラ表示エリア
        self.camera_label = ctk.CTkLabel(
            self.camera_frame, text="カメラを初期化中...",
            font=ctk.CTkFont(size=16)
        )
        self.camera_label.grid(row=1, column=0, padx=15, pady=15, sticky="nsew")

        # プレースホルダー画像を設定
        self._set_placeholder_image()

    def _set_placeholder_image(self):
        """プレースホルダー画像を設定"""
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder[:] = (40, 40, 40)
        cv2.putText(placeholder, "Camera Loading...", (180, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)
        self._display_frame(placeholder)

    def _create_settings_panel(self):
        """設定パネル"""
        self.settings_frame = ctk.CTkScrollableFrame(
            self, corner_radius=10, width=350
        )
        self.settings_frame.grid(row=0, column=1, padx=(10, 20), pady=(20, 10), sticky="nsew")

        # タイトル
        title = ctk.CTkLabel(
            self.settings_frame, text="設定",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title.pack(pady=(10, 20))

        # === ジェスチャー検知 ===
        self._create_gesture_settings()
        self._create_separator()

        # === 話者認識モデル ===
        self._create_model_settings()
        self._create_separator()

        # === 認識感度 ===
        self._create_sensitivity_settings()
        self._create_separator()

        # === 詳細設定 ===
        self._create_advanced_settings()
        self._create_separator()

        # === ボタン ===
        self._create_buttons()

    def _create_gesture_settings(self):
        """ジェスチャー設定"""
        frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        frame.pack(fill="x", pady=5)

        label = ctk.CTkLabel(
            frame, text="ジェスチャー検知",
            font=ctk.CTkFont(size=15, weight="bold")
        )
        label.pack(side="left")

        self.gesture_switch = ctk.CTkSwitch(
            frame, text="", width=50,
            command=self._on_gesture_toggle
        )
        self.gesture_switch.pack(side="right")
        if self.settings.get('gesture_enabled'):
            self.gesture_switch.select()

        desc = ctk.CTkLabel(
            self.settings_frame,
            text="手を挙げるジェスチャーで音声認識を起動",
            font=ctk.CTkFont(size=11), text_color="gray"
        )
        desc.pack(anchor="w")

    def _create_model_settings(self):
        """モデル設定"""
        label = ctk.CTkLabel(
            self.settings_frame, text="話者認識モデル",
            font=ctk.CTkFont(size=15, weight="bold")
        )
        label.pack(anchor="w", pady=(10, 5))

        model_map = {
            "dl": "Deep Learning (LSTM/CNN)",
            "svm": "SVM (Support Vector Machine)",
            "speechbrain": "SpeechBrain (実験的)"
        }
        current = model_map.get(self.settings.get('model_type'), "Deep Learning (LSTM/CNN)")

        self.model_var = ctk.StringVar(value=current)
        self.model_dropdown = ctk.CTkOptionMenu(
            self.settings_frame,
            variable=self.model_var,
            values=list(model_map.values()),
            width=280, height=35,
            command=self._on_model_change
        )
        self.model_dropdown.pack(anchor="w")

    def _create_sensitivity_settings(self):
        """感度設定"""
        frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        frame.pack(fill="x", pady=(10, 5))

        label = ctk.CTkLabel(
            frame, text="認識感度",
            font=ctk.CTkFont(size=15, weight="bold")
        )
        label.pack(side="left")

        self.sensitivity_label = ctk.CTkLabel(
            frame, text=f"{self.settings.get('sensitivity')}%",
            font=ctk.CTkFont(size=14), text_color="#3B8ED0"
        )
        self.sensitivity_label.pack(side="right")

        self.sensitivity_slider = ctk.CTkSlider(
            self.settings_frame,
            from_=10, to=100,
            number_of_steps=90,
            width=280,
            command=self._on_sensitivity_change
        )
        self.sensitivity_slider.set(self.settings.get('sensitivity'))
        self.sensitivity_slider.pack(anchor="w", pady=(5, 0))

        # 説明
        desc_frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        desc_frame.pack(fill="x")
        ctk.CTkLabel(desc_frame, text="低", font=ctk.CTkFont(size=10),
                     text_color="gray").pack(side="left")
        ctk.CTkLabel(desc_frame, text="高", font=ctk.CTkFont(size=10),
                     text_color="gray").pack(side="right", padx=(0, 40))

    def _create_advanced_settings(self):
        """詳細設定"""
        label = ctk.CTkLabel(
            self.settings_frame, text="詳細設定",
            font=ctk.CTkFont(size=15, weight="bold")
        )
        label.pack(anchor="w", pady=(10, 10))

        # キャッシュ時間
        cache_frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        cache_frame.pack(fill="x", pady=3)
        ctk.CTkLabel(cache_frame, text="認証キャッシュ (秒)",
                     font=ctk.CTkFont(size=13)).pack(side="left")
        self.cache_entry = ctk.CTkEntry(cache_frame, width=70, height=28)
        self.cache_entry.pack(side="right")
        self.cache_entry.insert(0, str(self.settings.get('cache_duration')))
        self.cache_entry.bind("<FocusOut>", self._on_cache_change)

        # ウェイク時間
        wake_frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        wake_frame.pack(fill="x", pady=3)
        ctk.CTkLabel(wake_frame, text="ウェイク持続 (秒)",
                     font=ctk.CTkFont(size=13)).pack(side="left")
        self.wake_entry = ctk.CTkEntry(wake_frame, width=70, height=28)
        self.wake_entry.pack(side="right")
        self.wake_entry.insert(0, str(int(self.settings.get('wake_duration'))))
        self.wake_entry.bind("<FocusOut>", self._on_wake_change)

        # ノイズ除去
        noise_frame = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        noise_frame.pack(fill="x", pady=3)
        ctk.CTkLabel(noise_frame, text="ノイズ除去",
                     font=ctk.CTkFont(size=13)).pack(side="left")
        self.noise_switch = ctk.CTkSwitch(
            noise_frame, text="", width=50,
            command=self._on_noise_toggle
        )
        self.noise_switch.pack(side="right")
        if self.settings.get('noise_reduction'):
            self.noise_switch.select()

    def _create_buttons(self):
        """ボタン"""
        # 保存ボタン
        self.save_button = ctk.CTkButton(
            self.settings_frame,
            text="設定を保存",
            font=ctk.CTkFont(size=15, weight="bold"),
            height=40, corner_radius=8,
            command=self._save_config
        )
        self.save_button.pack(fill="x", pady=(20, 10))

        # リセットボタン
        self.reset_button = ctk.CTkButton(
            self.settings_frame,
            text="デフォルトに戻す",
            font=ctk.CTkFont(size=13),
            height=35, corner_radius=8,
            fg_color="transparent",
            border_width=1,
            command=self._reset_settings
        )
        self.reset_button.pack(fill="x")

    def _create_separator(self):
        """セパレーター"""
        sep = ctk.CTkFrame(self.settings_frame, height=1, fg_color="gray30")
        sep.pack(fill="x", pady=15)

    def _create_status_bar(self):
        """ステータスバー"""
        self.status_bar = ctk.CTkFrame(self, height=40, corner_radius=0)
        self.status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

        self.status_label = ctk.CTkLabel(
            self.status_bar, text="準備完了",
            font=ctk.CTkFont(size=12)
        )
        self.status_label.pack(side="left", padx=20, pady=8)

        # バージョン情報
        version_label = ctk.CTkLabel(
            self.status_bar, text="Voice Controller v1.0",
            font=ctk.CTkFont(size=11), text_color="gray"
        )
        version_label.pack(side="right", padx=20, pady=8)

    def _start_threads(self):
        """バックグラウンドスレッドを開始"""
        # カメラスレッド
        self.camera_thread = CameraThread(
            self.settings,
            self.frame_queue,
            status_callback=self._update_status_threadsafe
        )
        self.camera_thread.start()

        # 音声スレッド
        self.audio_thread = AudioThread(
            self.settings,
            command_callback=self._on_command,
            status_callback=self._update_status_threadsafe
        )
        self.audio_thread.start()

    def _update_frame(self):
        """フレームを更新（メインスレッド）"""
        try:
            frame, is_active = self.frame_queue.get_nowait()
            self._display_frame(frame)

            # アクティブ状態を更新
            if is_active:
                self.active_indicator.configure(text="● Active", text_color="#00FF00")
                if self.audio_thread:
                    self.audio_thread.set_active(True)
            else:
                self.active_indicator.configure(text="● Standby", text_color="gray")
                if self.audio_thread:
                    self.audio_thread.set_active(False)

        except queue.Empty:
            pass

        # 次のフレーム更新をスケジュール
        self.after(30, self._update_frame)

    def _display_frame(self, frame):
        """フレームを表示"""
        # BGRからRGBに変換
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # PIL Imageに変換
        image = Image.fromarray(frame_rgb)

        # リサイズ（アスペクト比を維持）
        display_width = self.camera_label.winfo_width()
        display_height = self.camera_label.winfo_height()

        if display_width > 1 and display_height > 1:
            aspect = frame.shape[1] / frame.shape[0]
            if display_width / display_height > aspect:
                new_height = display_height
                new_width = int(new_height * aspect)
            else:
                new_width = display_width
                new_height = int(new_width / aspect)

            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # CTkImageに変換して表示
        ctk_image = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=(image.width, image.height)
        )
        self.camera_label.configure(image=ctk_image, text="")
        self.camera_label.image = ctk_image  # 参照を保持

    # === イベントハンドラ ===

    def _on_gesture_toggle(self):
        """ジェスチャー切り替え"""
        enabled = self.gesture_switch.get()
        self.settings.update(gesture_enabled=enabled)
        self._update_status(f"ジェスチャー検知: {'有効' if enabled else '無効'}")

    def _on_model_change(self, value):
        """モデル変更"""
        model_map = {
            "Deep Learning (LSTM/CNN)": "dl",
            "SVM (Support Vector Machine)": "svm",
            "SpeechBrain (実験的)": "speechbrain"
        }
        model_type = model_map.get(value, "dl")
        self.settings.update(model_type=model_type)

        # 音声スレッドにモデル再ロードを通知
        if self.audio_thread:
            self.audio_thread.reload_model()

        self._update_status(f"話者認識モデル: {model_type.upper()}")

    def _on_sensitivity_change(self, value):
        """感度変更"""
        sensitivity = int(value)
        self.sensitivity_label.configure(text=f"{sensitivity}%")
        self.settings.update(sensitivity=sensitivity)

    def _on_cache_change(self, event=None):
        """キャッシュ時間変更"""
        try:
            value = int(self.cache_entry.get())
            self.settings.update(cache_duration=value)
        except ValueError:
            pass

    def _on_wake_change(self, event=None):
        """ウェイク時間変更"""
        try:
            value = float(self.wake_entry.get())
            self.settings.update(wake_duration=value)
        except ValueError:
            pass

    def _on_noise_toggle(self):
        """ノイズ除去切り替え"""
        enabled = self.noise_switch.get()
        self.settings.update(noise_reduction=enabled)

    def _on_command(self, command: str):
        """音声コマンド受信"""
        self._update_status_threadsafe(f"コマンド: {command}")

    def _update_status(self, message: str):
        """ステータスを更新"""
        self.status_label.configure(text=message)

    def _update_status_threadsafe(self, message: str):
        """スレッドセーフなステータス更新"""
        self.after(0, lambda: self._update_status(message))

    def _save_config(self):
        """設定を保存"""
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')

        try:
            # 既存の設定を読み込み
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            # 設定を更新
            config['speaker_recognition']['type'] = self.settings.get('model_type')
            config['speaker_recognition']['verification_cache_duration'] = self.settings.get('cache_duration')
            config['speaker_recognition']['confidence_threshold'] = self.settings.get('sensitivity') / 100.0
            config['wake']['duration'] = self.settings.get('wake_duration')

            # 保存
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

            self._update_status("設定を保存しました")

        except Exception as e:
            self._update_status(f"保存エラー: {e}")

    def _reset_settings(self):
        """設定をリセット"""
        self.settings.update(
            gesture_enabled=True,
            model_type="dl",
            sensitivity=50,
            cache_duration=15,
            wake_duration=10.0,
            noise_reduction=True
        )

        # UIを更新
        self.gesture_switch.select()
        self.model_var.set("Deep Learning (LSTM/CNN)")
        self.sensitivity_slider.set(50)
        self.sensitivity_label.configure(text="50%")
        self.cache_entry.delete(0, "end")
        self.cache_entry.insert(0, "15")
        self.wake_entry.delete(0, "end")
        self.wake_entry.insert(0, "10")
        self.noise_switch.select()

        self._update_status("設定をリセットしました")

    def _on_closing(self):
        """終了時の処理"""
        self._update_status("終了中...")

        # スレッドを停止
        if self.camera_thread:
            self.camera_thread.stop()
        if self.audio_thread:
            self.audio_thread.stop()

        # 少し待機してからウィンドウを閉じる
        self.after(500, self.destroy)


def main():
    """メイン関数"""
    app = VoiceControllerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
