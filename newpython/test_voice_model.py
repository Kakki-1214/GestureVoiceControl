# test_voice_model.py - 音声ファイルで話者認識をテスト
import joblib
import torch
import soundfile as sf
import sys
import os

# torchaudio問題の回避
import torchaudio
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

from speechbrain.inference.speaker import EncoderClassifier

def test_voice_file(wav_file):
    """音声ファイルで話者認識をテスト"""
    
    # モデル読み込み
    print("モデルを読み込み中...")
    try:
        speaker_model = joblib.load('my_voice_model.pkl')
        speaker_encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    except Exception as e:
        print(f"エラー: モデルが見つかりません: {e}")
        print("先に train_voice.py を実行してください")
        return
    
    # 音声ファイル読み込み
    print(f"\n音声ファイルを分析中: {wav_file}")
    try:
        data, samplerate = sf.read(wav_file)
        
        # ステレオをモノラルに
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        
        # Tensorに変換
        signal = torch.from_numpy(data).float()
        if len(signal.shape) == 1:
            signal = signal.unsqueeze(0)
        
        # 特徴量抽出
        embeddings = speaker_encoder.encode_batch(signal)
        embedding = embeddings.squeeze().numpy()
        
    except Exception as e:
        print(f"エラー: 音声ファイルの読み込みに失敗しました: {e}")
        return
    
    # 予測
    try:
        prediction = speaker_model.predict([embedding])
        proba = speaker_model.predict_proba([embedding])[0]
        
        print("\n" + "="*60)
        print("話者認識結果")
        print("="*60)
        print(f"予測クラス: {prediction[0]}")
        print(f"クラスラベル: {speaker_model.classes_}")
        print(f"クラス確率: {proba}")
        
        # 登録者クラスの確信度を取得
        try:
            class_1_index = list(speaker_model.classes_).index(1)
            confidence_class_1 = proba[class_1_index]
        except ValueError:
            confidence_class_1 = 0.0
        
        max_confidence = max(proba)
        
        print(f"\n最大確信度: {max_confidence:.2%}")
        print(f"登録者の確信度: {confidence_class_1:.2%}")
        
        # 判定結果（閾値0.9）
        is_user = (confidence_class_1 >= 0.9)
        print(f"\n判定結果: {'✓ 登録ユーザー' if is_user else '✗ 未登録'}")
        
        if confidence_class_1 < 0.9:
            print(f"（閾値0.9に対して {confidence_class_1:.2%} - {0.9 - confidence_class_1:.2%} 不足）")
        
        print("="*60)
        
    except Exception as e:
        print(f"エラー: 予測に失敗しました: {e}")
        import traceback
        traceback.print_exc()

def main():
    print("="*60)
    print("話者認識モデル テストツール")
    print("="*60)
    
    if len(sys.argv) > 1:
        wav_file = sys.argv[1]
    else:
        print("\nWAVファイルのパスを入力してください:")
        print("例: my_voice_samples/my_001.wav")
        print("例: others_voice_samples/other_001.wav")
        wav_file = input("\nファイルパス: ").strip().strip('"')
    
    if not os.path.exists(wav_file):
        print(f"\nエラー: ファイルが見つかりません: {wav_file}")
        return
    
    test_voice_file(wav_file)
    
    print("\n別のファイルをテストしますか？ (y/n): ", end="")
    if input().strip().lower() == 'y':
        main()

if __name__ == "__main__":
    main()
