"""
話者認識サービス

config.yamlの設定に基づいて適切な話者認識実装を提供します。

使用例:
    from services.speaker_recognition import create_recognizer

    config = load_config()
    recognizer = create_recognizer(config)
    result = recognizer.recognize(audio_data)
"""

from .base import SpeakerRecognizerBase, RecognitionResult
from .svm_recognizer import SVMRecognizer
from .dl_recognizer import DLRecognizer

# 利用可能な認識器タイプ
RECOGNIZER_TYPES = {
    'svm': SVMRecognizer,
    'dl': DLRecognizer,
    'deep_learning': DLRecognizer,
}


def create_recognizer(config: dict) -> SpeakerRecognizerBase:
    """
    設定に基づいて適切な話者認識器を作成

    Args:
        config: アプリケーション全体の設定辞書
                speaker_recognition.type で認識器タイプを指定
                  - 'svm': SVMベース
                  - 'dl' or 'deep_learning': ディープラーニングベース

    Returns:
        SpeakerRecognizerBase: 話者認識器インスタンス

    Example:
        config = {
            'speaker_recognition': {
                'type': 'dl',
                'model_path': 'speaker_model_dl.keras',
                'confidence_threshold': 0.5
            }
        }
        recognizer = create_recognizer(config)
    """
    speaker_config = config.get('speaker_recognition', {})
    recognizer_type = speaker_config.get('type', 'dl').lower()

    if recognizer_type not in RECOGNIZER_TYPES:
        print(f"警告: 未知の認識器タイプ '{recognizer_type}'。'dl'を使用します。")
        recognizer_type = 'dl'

    recognizer_class = RECOGNIZER_TYPES[recognizer_type]
    recognizer = recognizer_class(speaker_config)

    # モデルをロード
    if not recognizer.load_model():
        print(f"警告: {recognizer_type}モデルのロードに失敗しました")

    return recognizer


__all__ = [
    'SpeakerRecognizerBase',
    'RecognitionResult',
    'SVMRecognizer',
    'DLRecognizer',
    'create_recognizer',
    'RECOGNIZER_TYPES',
]
