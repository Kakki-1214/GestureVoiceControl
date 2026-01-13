# record_voice.py - リアルタイムマイクで音声を録音
import speech_recognition as sr
import os
import time

def record_samples(output_dir, num_samples=20, label="my"):
    """
    リアルタイムマイクで音声サンプルを録音
    
    Args:
        output_dir: 保存先フォルダ
        num_samples: 録音する数
        label: ファイル名のラベル（my or other）
    """
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    
    # ノイズ調整
    print("環境ノイズを調整中...")
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=2)
    print("調整完了！\n")
    
    # 自然な声で録音するためのガイド
    if label == "my":
        print("=" * 60)
        print("重要: 自然な声で録音してください！")
        print("=" * 60)
        print("✓ 普段話すような自然な声で")
        print("✓ 意識せず、リラックスして")
        print("✓ 様々な音量・トーンで話してください")
        print("=" * 60)
        print()
    
    # 録音用のセリフリスト
    sample_phrases = [
        "おはようございます、今日も一日頑張りましょう",
        "タスクを開始します",
        "人工知能について調べています",
        "プログラミングの勉強をしています",
        "今日の天気は晴れですね",
        "コーヒーを飲みながら作業中です",
        "もう少しで完成しそうです",
        "明日の予定を確認しておきます",
        "データを分析してみましょう",
        "システムを起動します",
        "レポートを作成しています",
        "会議の準備をしています",
        "メールをチェックします",
        "資料を整理しておきます",
        "少し休憩しましょうか",
        "進捗を確認します",
        "設定を変更します",
        "ファイルを保存しました",
        "もう一度試してみます",
        "問題ないようですね",
        "確認できました",
        "了解しました",
        "ありがとうございます",
        "よろしくお願いします",
        "お疲れ様でした",
        "それでは始めましょう",
        "もう少し時間がかかりそうです",
        "順調に進んでいます",
        "問題が発生しました",
        "解決方法を探しています"
    ]
    
    # 出力フォルダを作成
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"{'='*60}")
    print(f"{num_samples}個の音声サンプルを録音します")
    print(f"保存先: {output_dir}")
    print(f"{'='*60}\n")
    
    for i in range(num_samples):
        # セリフを表示（ループで表示）
        if label == "my" and i < len(sample_phrases):
            print(f"\n[{i+1}/{num_samples}] 次のセリフを読んでください:")
            print(f"  → 「{sample_phrases[i]}」")
        else:
            print(f"\n[{i+1}/{num_samples}] 準備完了。何か話してください...")
        
        try:
            with microphone as source:
                # 5秒間録音
                audio = recognizer.listen(source, timeout=10, phrase_time_limit=5)
            
            # WAVファイルとして保存
            filename = f"{label}_{i+1:03d}.wav"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, "wb") as f:
                f.write(audio.get_wav_data())
            
            print(f"✓ 保存しました: {filename}")
            
            # 少し待機
            time.sleep(0.5)
            
        except sr.WaitTimeoutError:
            print("✗ タイムアウト: 音声が検出されませんでした")
            i -= 1  # やり直し
        except Exception as e:
            print(f"✗ エラー: {e}")
    
    print(f"\n{'='*60}")
    print(f"録音完了！ {num_samples}個のファイルを保存しました")
    print(f"{'='*60}")

def main():
    print("="*60)
    print("音声サンプル録音ツール")
    print("="*60)
    print("\n何を録音しますか？")
    print("1. 自分の声 (my_voice_samples)")
    print("2. 他人の声 (others_voice_samples)")
    
    choice = input("\n選択 (1 or 2): ").strip()
    
    if choice == "1":
        output_dir = "my_voice_samples"
        label = "my"
        print("\n自分の声を録音します")
    elif choice == "2":
        output_dir = "others_voice_samples"
        label = "other"
        print("\n他人の声を録音します")
    else:
        print("無効な選択です")
        return
    
    num_samples = input("録音する数 (デフォルト: 20): ").strip()
    num_samples = int(num_samples) if num_samples.isdigit() else 20
    
    print("\n" + "="*60)
    input("準備ができたらEnterキーを押してください...")
    print()
    
    record_samples(output_dir, num_samples, label)
    
    print("\n次のステップ:")
    print("  python train_voice.py を実行してモデルを再トレーニングしてください")

if __name__ == "__main__":
    main()
