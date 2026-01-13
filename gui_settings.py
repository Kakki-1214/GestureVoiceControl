"""
設定GUI - CustomTkinter版

モダンなダークテーマの設定画面を提供します。
"""

import customtkinter as ctk
from typing import Optional


class SettingsWindow(ctk.CTk):
    """設定ウィンドウ"""

    def __init__(self):
        super().__init__()

        # ウィンドウ設定
        self.title("Voice Controller - 設定")
        self.geometry("500x600")
        self.resizable(False, False)

        # テーマ設定
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # UIを構築
        self._create_widgets()

    def _create_widgets(self):
        """ウィジェットを作成"""

        # メインフレーム
        self.main_frame = ctk.CTkFrame(self, corner_radius=0)
        self.main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # タイトル
        self.title_label = ctk.CTkLabel(
            self.main_frame,
            text="Voice Controller 設定",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.title_label.pack(pady=(10, 30))

        # === ジェスチャー検知セクション ===
        self._create_gesture_section()

        # セパレーター
        self._create_separator()

        # === 音声認識モデルセクション ===
        self._create_model_section()

        # セパレーター
        self._create_separator()

        # === 認識感度セクション ===
        self._create_sensitivity_section()

        # セパレーター
        self._create_separator()

        # === 詳細設定セクション ===
        self._create_advanced_section()

        # スペーサー
        spacer = ctk.CTkFrame(self.main_frame, height=20, fg_color="transparent")
        spacer.pack(fill="x")

        # === 保存ボタン ===
        self._create_save_button()

    def _create_gesture_section(self):
        """ジェスチャー検知セクション"""
        section_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        section_frame.pack(fill="x", pady=10)

        # ラベルとスイッチを横並び
        label = ctk.CTkLabel(
            section_frame,
            text="ジェスチャー検知",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        label.pack(side="left")

        self.gesture_switch = ctk.CTkSwitch(
            section_frame,
            text="",
            onvalue=True,
            offvalue=False,
            width=50
        )
        self.gesture_switch.pack(side="right")
        self.gesture_switch.select()  # デフォルトでON

        # 説明
        desc_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        desc_frame.pack(fill="x")
        desc = ctk.CTkLabel(
            desc_frame,
            text="手を挙げるジェスチャーで音声認識を起動します",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        desc.pack(anchor="w")

    def _create_model_section(self):
        """音声認識モデルセクション"""
        section_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        section_frame.pack(fill="x", pady=10)

        label = ctk.CTkLabel(
            section_frame,
            text="話者認識モデル",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        label.pack(anchor="w")

        # モデル選択ドロップダウン
        model_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        model_frame.pack(fill="x", pady=(5, 0))

        self.model_var = ctk.StringVar(value="Deep Learning (LSTM/CNN)")
        self.model_dropdown = ctk.CTkOptionMenu(
            model_frame,
            variable=self.model_var,
            values=[
                "Deep Learning (LSTM/CNN)",
                "SVM (Support Vector Machine)",
                "SpeechBrain (実験的)"
            ],
            width=300,
            height=35,
            font=ctk.CTkFont(size=14),
            dropdown_font=ctk.CTkFont(size=13)
        )
        self.model_dropdown.pack(anchor="w")

        # モデル説明
        self.model_desc = ctk.CTkLabel(
            self.main_frame,
            text="ニューラルネットワークによる高精度な話者認識",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.model_desc.pack(anchor="w", pady=(5, 0))

    def _create_sensitivity_section(self):
        """認識感度セクション"""
        section_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        section_frame.pack(fill="x", pady=10)

        # タイトル行
        title_row = ctk.CTkFrame(section_frame, fg_color="transparent")
        title_row.pack(fill="x")

        label = ctk.CTkLabel(
            title_row,
            text="認識感度",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        label.pack(side="left")

        self.sensitivity_value_label = ctk.CTkLabel(
            title_row,
            text="50%",
            font=ctk.CTkFont(size=14),
            text_color="#3B8ED0"
        )
        self.sensitivity_value_label.pack(side="right")

        # スライダー
        slider_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        slider_frame.pack(fill="x", pady=(5, 0))

        self.sensitivity_slider = ctk.CTkSlider(
            slider_frame,
            from_=0,
            to=100,
            number_of_steps=100,
            width=400,
            command=self._on_sensitivity_change
        )
        self.sensitivity_slider.set(50)
        self.sensitivity_slider.pack(anchor="w")

        # 説明ラベル
        desc_row = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        desc_row.pack(fill="x", pady=(5, 0))

        low_label = ctk.CTkLabel(
            desc_row,
            text="低 (誤認識少)",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        low_label.pack(side="left")

        high_label = ctk.CTkLabel(
            desc_row,
            text="高 (反応良)",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        high_label.pack(side="right", padx=(0, 60))

    def _create_advanced_section(self):
        """詳細設定セクション"""
        section_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        section_frame.pack(fill="x", pady=10)

        label = ctk.CTkLabel(
            section_frame,
            text="詳細設定",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        label.pack(anchor="w")

        # 詳細設定項目
        options_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        options_frame.pack(fill="x", pady=(5, 0))

        # キャッシュ時間
        cache_row = ctk.CTkFrame(options_frame, fg_color="transparent")
        cache_row.pack(fill="x", pady=5)

        cache_label = ctk.CTkLabel(
            cache_row,
            text="認証キャッシュ時間 (秒)",
            font=ctk.CTkFont(size=13)
        )
        cache_label.pack(side="left")

        self.cache_entry = ctk.CTkEntry(
            cache_row,
            width=80,
            height=30,
            placeholder_text="15"
        )
        self.cache_entry.pack(side="right")
        self.cache_entry.insert(0, "15")

        # ウェイク持続時間
        wake_row = ctk.CTkFrame(options_frame, fg_color="transparent")
        wake_row.pack(fill="x", pady=5)

        wake_label = ctk.CTkLabel(
            wake_row,
            text="ウェイク持続時間 (秒)",
            font=ctk.CTkFont(size=13)
        )
        wake_label.pack(side="left")

        self.wake_entry = ctk.CTkEntry(
            wake_row,
            width=80,
            height=30,
            placeholder_text="10"
        )
        self.wake_entry.pack(side="right")
        self.wake_entry.insert(0, "10")

        # ノイズ除去
        noise_row = ctk.CTkFrame(options_frame, fg_color="transparent")
        noise_row.pack(fill="x", pady=5)

        noise_label = ctk.CTkLabel(
            noise_row,
            text="ノイズ除去",
            font=ctk.CTkFont(size=13)
        )
        noise_label.pack(side="left")

        self.noise_switch = ctk.CTkSwitch(
            noise_row,
            text="",
            width=50
        )
        self.noise_switch.pack(side="right")
        self.noise_switch.select()

    def _create_save_button(self):
        """保存ボタン"""
        button_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        button_frame.pack(fill="x", pady=(20, 10))

        self.save_button = ctk.CTkButton(
            button_frame,
            text="設定を保存",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=45,
            corner_radius=8,
            command=self._on_save_click
        )
        self.save_button.pack(fill="x")

        # ステータスラベル
        self.status_label = ctk.CTkLabel(
            self.main_frame,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="green"
        )
        self.status_label.pack()

    def _create_separator(self):
        """セパレーター（区切り線）"""
        separator = ctk.CTkFrame(
            self.main_frame,
            height=1,
            fg_color="gray30"
        )
        separator.pack(fill="x", pady=15)

    def _on_sensitivity_change(self, value):
        """感度スライダー変更時"""
        self.sensitivity_value_label.configure(text=f"{int(value)}%")

    def _on_save_click(self):
        """保存ボタンクリック時（プレースホルダー）"""
        self.status_label.configure(
            text="設定を保存しました",
            text_color="green"
        )
        # 2秒後にステータスをクリア
        self.after(2000, lambda: self.status_label.configure(text=""))

    def get_settings(self) -> dict:
        """現在の設定を取得"""
        model_map = {
            "Deep Learning (LSTM/CNN)": "dl",
            "SVM (Support Vector Machine)": "svm",
            "SpeechBrain (実験的)": "speechbrain"
        }

        return {
            "gesture_enabled": self.gesture_switch.get(),
            "model_type": model_map.get(self.model_var.get(), "dl"),
            "sensitivity": int(self.sensitivity_slider.get()),
            "cache_duration": int(self.cache_entry.get() or 15),
            "wake_duration": int(self.wake_entry.get() or 10),
            "noise_reduction": self.noise_switch.get()
        }


def main():
    """メイン関数"""
    app = SettingsWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
