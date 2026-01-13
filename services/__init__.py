"""
サービスモジュール

各種機能をサービスとして提供します。
"""

from .speaker_recognition import create_recognizer, RecognitionResult

__all__ = ['create_recognizer', 'RecognitionResult']
