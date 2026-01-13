"""
話者認識の抽象基底クラス

すべての話者認識実装はこのクラスを継承し、
共通インターフェースを実装する必要があります。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional, Any
import os


@dataclass
class RecognitionResult:
    """話者認識の結果を格納するデータクラス"""
    is_registered: bool  # 登録話者かどうか
    confidence: float    # 確信度 (0.0 - 1.0)
    raw_output: Optional[Any] = None  # モデル固有の生の出力


class SpeakerRecognizerBase(ABC):
    """
    話者認識の抽象基底クラス

    すべての話者認識実装（SVM、DL、SpeechBrainなど）は
    このクラスを継承し、以下のメソッドを実装する必要があります。
    """

    def __init__(self, config: dict):
        """
        初期化

        Args:
            config: 設定辞書（config.yamlから読み込まれた設定）
        """
        self.config = config
        self._model = None
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """モデルがロード済みかどうか"""
        return self._is_loaded

    @abstractmethod
    def load_model(self) -> bool:
        """
        モデルをロードする

        Returns:
            bool: ロードに成功した場合True
        """
        pass

    @abstractmethod
    def recognize(self, audio_data) -> RecognitionResult:
        """
        音声データから話者を認識する

        Args:
            audio_data: speech_recognition.AudioData オブジェクト

        Returns:
            RecognitionResult: 認識結果
        """
        pass

    @abstractmethod
    def update(self, audio_data, label: int) -> bool:
        """
        フィードバックに基づいてモデルを更新する（オンライン学習）

        Args:
            audio_data: speech_recognition.AudioData オブジェクト
            label: 正解ラベル (1: 登録話者, 0: 未登録話者)

        Returns:
            bool: 更新に成功した場合True
        """
        pass

    @abstractmethod
    def train(self, my_voice_dir: str, others_voice_dir: str) -> bool:
        """
        モデルを学習する

        Args:
            my_voice_dir: 自分の音声ファイルのディレクトリ
            others_voice_dir: 他人の音声ファイルのディレクトリ

        Returns:
            bool: 学習に成功した場合True
        """
        pass

    def get_model_info(self) -> dict:
        """
        モデルの情報を取得する

        Returns:
            dict: モデル名、パス、ロード状態などの情報
        """
        return {
            "type": self.__class__.__name__,
            "is_loaded": self._is_loaded,
            "config": self.config
        }


def get_base_dir() -> str:
    """プロジェクトのベースディレクトリを取得"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
