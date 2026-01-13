import subprocess
import time
import pygetwindow as gw
import speech_recognition as sr
import cv2
from ultralytics import YOLO  
import gc
from collections import deque
from window_controller import WindowController, WindowSnapper
import joblib
import torch
import numpy as np
import tempfile
import os
import sys

# =========================================================
# torchaudio問題の回避パッチ
# =========================================================
import torchaudio

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

try:
    import soundfile as sf
except ImportError:
    print("エラー: soundfile がインストールされていません。")
    print("pip install soundfile を実行してください。")
    sys.exit(1)

from speechbrain.inference.speaker import EncoderClassifier

# optional tkinter import (for headless envs may fail)
try:
    import tkinter as tk
    has_tk = True
except Exception:
    tk = None
    has_tk = False

# 話者認識モデルのロード
try:
    print("話者認識モデルを読み込み中...")
    speaker_model = joblib.load('my_voice_model.pkl')
    speaker_encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    has_speaker_model = True
    print("話者認識モデルをロードしました。")
except Exception as e:
    print(f"警告: 話者認識モデルのロードに失敗しました: {e}")
    print("事前に train_voice.py を実行してモデルを作成してください。")
    has_speaker_model = False
    speaker_encoder = None

def extract_embedding_from_audio(audio_data, save_debug=False):
    """AudioDataオブジェクトから特徴量ベクトルを抽出（soundfile使用）"""
    temp_fname = None
    try:
        # AudioDataオブジェクトからwavデータを一時ファイルに保存
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data.get_wav_data())
            temp_fname = tmp.name
        
        # デバッグ用: リアルタイム音声を保存
        if save_debug:
            import shutil
            debug_path = os.path.join(os.path.dirname(__file__), "debug_realtime.wav")
            shutil.copy(temp_fname, debug_path)
            print(f"デバッグ: リアルタイム音声を保存しました: {debug_path}")
        
        # soundfileで読み込み（torchaudioを使わない）
        data, samplerate = sf.read(temp_fname)
        
        # ステレオ(2ch)なら平均をとってモノラル化
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        
        # AI用データ型(Tensor)に変換
        signal = torch.from_numpy(data).float()
        
        # 次元を合わせる
        if len(signal.shape) == 1:
            signal = signal.unsqueeze(0)
        
        # 特徴量抽出
        embeddings = speaker_encoder.encode_batch(signal)
        return embeddings.squeeze().numpy()
    except Exception as e:
        print(f"特徴量抽出エラー: {e}")
        return None
    finally:
        # 一時ファイルを削除
        if temp_fname and os.path.exists(temp_fname):
            try:
                os.remove(temp_fname)
            except Exception:
                pass

def is_registered_speaker(audio_data):
    """登録ユーザーかどうか判定"""
    if not has_speaker_model or speaker_encoder is None:
        return True, 1.0  # モデルがない場合は常に許可
    
    try:
        # デバッグ用: リアルタイム音声を保存（最初の1回のみ）
        embedding = extract_embedding_from_audio(audio_data, save_debug=True)
        if embedding is None:
            return False, 0.0
        
        # SVCで予測
        prediction = speaker_model.predict([embedding])
        proba = speaker_model.predict_proba([embedding])[0]
        
        # デバッグ情報を追加
        print(f"予測クラス: {prediction[0]}")
        print(f"クラス確率: {proba}")
        print(f"クラスラベル: {speaker_model.classes_}")
        
        # 最大確信度（表示用）
        max_confidence = max(proba)
        
        # クラス1（登録者）のインデックスを見つける
        try:
            class_1_index = list(speaker_model.classes_).index(1)
            confidence_class_1 = proba[class_1_index]
        except ValueError:
            # クラス1が存在しない場合
            print("警告: クラス1（登録者）がモデルに存在しません")
            confidence_class_1 = 0.0
        
        # 登録者クラスの確信度が0.9以上なら登録者とみなす
        is_user = (confidence_class_1 >= 0.8)
        
        print(f"話者認識: {'登録ユーザー' if is_user else '未登録'} (確信度: {max_confidence:.2f}, 登録者: {confidence_class_1:.2f})")
        
        return is_user, max_confidence
    except Exception as e:
        print(f"話者認識エラー: {e}")
        import traceback
        traceback.print_exc()
        return False, 0.0

# アプリのレイアウト
layouts = {
    "タスク": [
    {"path": r"C:\Program Files\WindowsApps\MSTeams_25153.1010.3727.5483_x64__8wekyb3d8bbwe\ms-teams.exe", "title": "Teams", "x": 0, "y": 0, "width": 768, "height": 600},
    {"path": r"C:\Users\81708\AppData\Local\Programs\Microsoft VS Code\Code.exe", "title": "Visual Studio Code","x": 600, "y": 0, "width": 800, "height": 600}
    ],
    "人工知能": [
        {"path": r"C:\Program Files\WindowsApps\MSTeams_25153.1010.3727.5483_x64__8wekyb3d8bbwe\ms-teams.exe", "title": "Teams", "x": 0, "y": 0, "width": 768, "height": 1200},
        {"path": r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE", "title": "word", "x": 767, "y": 0, "width": 1153, "height": 1200}
    ],
    "よろしくお願いします":[
        {"path": r"C:\Program Files\WindowsApps\MSTeams_25153.1010.3727.5483_x64__8wekyb3d8bbwe\ms-teams.exe", "title": "Teams", "x": 0, "y": 0, "width": 768, "height": 600},
        {"path": "notepad.exe","title": "無題 - メモ帳","x": 600, "y": 0, "width": 800, "height": 600}
    ],
    "プログラミング": [
        {"path": r"C:\Users\81708\AppData\Local\Programs\Microsoft VS Code\Code.exe", "title": "Visual Studio Code","x": 600, "y": 0, "width": 800, "height": 600},
        {"path":r"C:\Program Files\Google\Chrome\Application\chrome.exe","title":"Google chrome","x": 0, "y": 0, "width": 768, "height": 1200},
        {"path": r"C:\xampp\xampp-control.exe", "title": "xampp", "x": 0, "y": 0, "width": 960, "height": 600}
    ]
}
window_controller = WindowController()
def wait_for_window(title, timeout=20, check_interval=0.5): # タイムアウトとチェック間隔を調整
    """指定されたタイトルのウィンドウを待機し、見つかったら返す"""
    start_time = time.time()
    while time.time() - start_time < timeout:
        windows = gw.getWindowsWithTitle(title)
        if windows:
            # 取得したウィンドウが有効な状態か追加でチェックする
            # 例えば、isMinimizedがFalseであるか、幅や高さが0以上かなど
            # 今回は単純にウィンドウが存在するかで判断
            return windows[0]
        time.sleep(check_interval) 
    return None

def list_open_windows(): 
    windows = gw.getAllWindows()
    print("現在開いているウィンドウ一覧:")
    for win in windows:
        if win.title:  # タイトルが空でないもののみ表示
            print(f"- {win.title}")

def apply_layout(layout):
    for app_info in layout:
        app_path = app_info["path"]
        app_title = app_info["title"]
        
        # 既にウィンドウが存在するか確認（二重起動防止）
        existing_windows = gw.getWindowsWithTitle(app_title)
        # if existing_windows:
        #     print(f"'{app_title}' は既に起動しています。既存のウィンドウを再利用します。")
        #     win = existing_windows[0]
        # else:
        try:
                print(f"'{app_title}' ({app_path}) を起動中...")
                subprocess.Popen(app_path)
                # UWPアプリの場合、Popenが成功してもすぐにウィンドウが表示されないことがある
                # または、管理者権限が必要な場合はここでエラーになる
        except FileNotFoundError:
                print(f"エラー: {app_path} が見つかりません。パスを確認してください。")
                continue
        except OSError as e:
                # WinError 740 (管理者権限不足) など
                print(f"エラー: '{app_title}' の起動中に問題が発生しました: {e}")
                print("このアプリケーションの起動には管理者権限が必要な場合があります。")
                continue
        
            # ウィンドウが完全に起動するまで待機
        win = wait_for_window(app_title, timeout=20) # タイムアウトを長めに設定
        if not win:
                print(f"警告: '{app_title}' のウィンドウがタイムアウト時間内に見つかりませんでした。")
                continue
        
        # ウィンドウが見つかった場合、状態を調整して配置
        try:
            if app_title == "Visual Studio Code":
                snapper = WindowSnapper()
                snapper.snap(app_title, "right")  # 例: 右にスナップ
            for app_info in layout:
                app_path = app_info["path"]
                app_title = app_info["title"]
                existing_windows = gw.getWindowsWithTitle(app_title)
                # if existing_windows:
                #     print(f"'{app_title}' は既に起動しています。既存のウィンドウを再利用します。")
                #     win = existing_windows[0]

            if win.isMinimized:
                win.restore()
            win.activate()  # 最前面に持ってくる
            time.sleep(0.5) # アクティベート後の安定化のために少し待機
            win.moveTo(app_info["x"], app_info["y"])
            win.resizeTo(app_info["width"], app_info["height"])
            print(f"'{app_title}' を配置しました。")
        except Exception as e:
            print(f"エラー: '{app_title}' のウィンドウ操作中に問題が発生しました: {e}")
            # エラーが発生した場合でも次のアプリの処理を続ける
            continue
        



# 音声認識
def process_audio_command(recognizer, audio):
    print("-> 音声入力を処理中...")

    # 話者認識チェック
    if has_speaker_model:
        is_user, confidence = is_registered_speaker(audio)
        if not is_user:
            print(f"話者認識: 未登録の声です。(確信度: {confidence:.2f}) -> 処理をスキップします。")
            return
        print(f"話者認識: 登録されたユーザーの声です。(確信度: {confidence:.2f})")

    try:
        command = recognizer.recognize_google(audio, language="ja-JP")
        print(f"認識されたコマンド: {command}")

        if command == "シャットダウン":
            print("シャットダウンコマンドを認識しました。全ウィンドウを閉じてプログラムを終了します。")
            # すべてのウィンドウを閉じる（pygetwindowで可能なものを閉じる）
            windows = gw.getAllWindows()
            for win in windows:
                try:
                    win.close()
                except Exception as e:
                    print(f"ウィンドウ閉じる際のエラー: {e}")
            # OpenCVウィンドウを閉じる
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
            # Tkウィンドウがあれば破棄
            try:
                global recognition_window
                if 'recognition_window' in globals() and recognition_window is not None:
                    try:
                        recognition_window.destroy()
                    except Exception:
                        pass
            except Exception:
                pass
            # プロセス終了
            import os
            os._exit(0)
        elif command in layouts:
            print(f"'{command}' のレイアウトを適用中...")
            apply_layout(layouts[command])
        else:
            print(f"コマンド '{command}' に対応するレイアウトが見つかりません。")
    except sr.UnknownValueError:
        pass
    except sr.RequestError as e:
        print(f"Google音声認識サービスに接続できませんでした: {e}")

def main():
    # 必要なタイミングで初期化
    model = YOLO(r"C:\newpython\yolov8n-pose.pt")
    # VideoCaptureのバックエンド指定でWindowsの遅延を減らす
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    except Exception:
        cap = cv2.VideoCapture(0)
    # 処理負荷と検出精度のバランスを取るため解像度を上げる
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    # 音声認識関連の初期化
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    # with文内でノイズ調整のみ実施
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)
    # 以降はwith文外でmicrophoneを使う

    is_listening = False
    stop_listening_callback = None
    # recognition_window をグローバルで扱う
    global recognition_window
    recognition_window = None  # 認識中ウィンドウ用

    print("YOLOv8を使用してジェスチャー認識を開始します。")
    print("カメラに向かって手を挙げている間、音声認識が有効になります。")
    print("カメラウィンドウで 'Esc' キーを押すと終了します。")

    frame_count = 0  # フレームカウンタ追加
    # 手挙げ検出のスムージング用バッファ
    raise_history = deque(maxlen=7)
    # ヒステリシス閾値（開始/停止）
    raise_start_threshold = 0.6
    raise_stop_threshold = 0.4

    # メインループ
    # tkinter はオプション: ない場合は表示関連をスキップ
    if has_tk:
        import tkinter as tk

    # OpenCVウィンドウを事前に作成し、固定サイズにすることで外部からの検出を安定させる
    cam_window_name = 'YOLOv8 Pose Estimation'
    try:
        cv2.namedWindow(cam_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cam_window_name, 500, 500)
    except Exception:
        # GUIが利用できない環境では例外が出ることがあるが処理は継続
        pass

    # カメラウィンドウを最大化して最背面に設定
    try:
        cv2.namedWindow(cam_window_name, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(cam_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # 最背面に移動するための設定
        import pygetwindow as gw
        cam_window = gw.getWindowsWithTitle(cam_window_name)
        if cam_window:
            cam_window[0].minimize()  # 一度最小化
            cam_window[0].restore()  # 復元して最背面に移動
            cam_window[0].lower()  # 明示的に最背面に移動
    except Exception:
        pass

    # カメラウィンドウを中央に固定
    try:
        import pygetwindow as gw
        screen_width = gw.getWindowsWithTitle(cam_window_name)[0].width
        screen_height = gw.getWindowsWithTitle(cam_window_name)[0].height
        window_width = 500  # ウィンドウの幅
        window_height = 500  # ウィンドウの高さ
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        cv2.moveWindow(cam_window_name, x, y)
    except Exception:
        pass

    # カメラウィンドウのサイズを適切に設定
    try:
        window_width = 800  # 適切な幅に設定
        window_height = 600  # 適切な高さに設定
        cv2.resizeWindow(cam_window_name, window_width, window_height)
    except Exception:
        pass

    # 認識中ウィンドウを常に最前面に設定
    if has_tk and recognition_window is not None:
        try:
            recognition_window.attributes('-topmost', True)
        except Exception:
            pass

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        # YOLOモデルでポーズ推定を実行（stream=Falseで高速化）
        results = model(image, stream=False, verbose=False)

        hand_is_raised_frame = False
        # 検出結果をループ — より堅牢な判定: 手首が肩や鼻より上にあるかを確認
        for r in results:
            # r.keypoints.xy は人物ごとのキーポイント配列 (Nx17x2)
            keypoints = r.keypoints.xy
            if keypoints.numel() > 0:
                for person_kps in keypoints:
                    # COCO順序に基づくインデックス
                    # 0:nose, 5:left_shoulder, 6:right_shoulder, 9:left_wrist, 10:right_wrist
                    try:
                        nose = person_kps[0]
                        l_sh = person_kps[5]
                        r_sh = person_kps[6]
                        l_wr = person_kps[9]
                        r_wr = person_kps[10]
                    except Exception:
                        # 期待する数のキーポイントがない場合はスキップ
                        continue

                    img_height, img_width = image.shape[:2]
                    # 有効な検出かチェック（x,yがゼロでないこと）
                    def valid(kp):
                        return (kp[0] > 0) and (kp[1] > 0)

                    shoulders = []
                    if valid(l_sh):
                        shoulders.append(l_sh[1])
                    if valid(r_sh):
                        shoulders.append(r_sh[1])
                    # 代表肩高さを取得
                    if shoulders:
                        shoulder_y = min(shoulders)
                    else:
                        shoulder_y = None

                    nose_y = nose[1] if valid(nose) else None

                    # マージン（画像高さの割合）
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

            # 検出結果を画像に描画
            image = r.plot()

        # フレーム単位のスムージング
        raise_history.append(1 if hand_is_raised_frame else 0)
        avg = sum(raise_history) / len(raise_history)
        # ヒステリシスで安定化
        if not hasattr(main, "hand_is_raised_state"):
            main.hand_is_raised_state = False
        if not main.hand_is_raised_state and avg >= raise_start_threshold:
            main.hand_is_raised_state = True
        elif main.hand_is_raised_state and avg <= raise_stop_threshold:
            main.hand_is_raised_state = False

        hand_is_raised = main.hand_is_raised_state

        # 「認識中」ウィンドウの表示・非表示制御 (tkが利用可能な場合のみ)
        if has_tk:
            if hand_is_raised and recognition_window is None:
                try:
                    recognition_window = tk.Tk()
                    recognition_window.title("認識中")
                    # 画面右上に配置（サイズ 500x500）
                    window_width = 500
                    window_height = 500
                    try:
                        screen_width = recognition_window.winfo_screenwidth()
                        x = screen_width - window_width
                        y = 0
                    except:
                        x = 1000
                        y = 0
                    recognition_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
                    label = tk.Label(recognition_window, text="認識中...", font=("Meiryo", 24))
                    label.pack(expand=True)
                    recognition_window.attributes("-topmost", True)
                    recognition_window.update()
                except Exception as e:
                    print(f"認識ウィンドウの作成に失敗しました: {e}")
                    recognition_window = None
            elif not hand_is_raised and recognition_window is not None:
                try:
                    recognition_window.destroy()
                except Exception:
                    pass
                recognition_window = None

        #リスニング
        if hand_is_raised and not is_listening:
            is_listening = True
            print("\n手を認識：リスニングを開始します... (手を下げると停止)")
            stop_listening_callback = recognizer.listen_in_background(
                microphone, process_audio_command, phrase_time_limit=5
            )
        elif not hand_is_raised and is_listening:
            is_listening = False
            print("手を下げました：リスニングを停止します。")
            if stop_listening_callback:
                stop_listening_callback(wait_for_stop=False)
                stop_listening_callback = None

        # 現在の状態を画面に表示
        status_text = ""
        status_color = (0, 0, 0)
        if is_listening:
            status_text = "Listening..."
            status_color = (0, 255, 0)
        cv2.putText(image, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)

        # カメラ映像ウィンドウを表示（ウィンドウ自体は事前に500x500に固定）
        try:
            cv2.imshow(cam_window_name, image)
        except Exception:
            # イメージ表示できない環境でも継続
            pass
        # 認識中ウィンドウが表示されている場合のみ位置調整 (tkがある場合)
        if has_tk and recognition_window is not None:
            window_width = 500
            window_height = 500
            try:
                screen_width = recognition_window.winfo_screenwidth()
                x = screen_width - window_width
                y = 0  # 認識中ウィンドウの位置を固定
                recognition_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
            except Exception:
                pass

        if cv2.waitKey(5) & 0xFF == 27:
            break
        del results
        del image
        gc.collect()  # メモリ開放を強制

        # メモリ解放を10フレームごとに
        frame_count += 1
        if frame_count % 10 == 0:
            gc.collect()

    # プログラム終了時
    print("プログラムを終了します。")
    if is_listening and stop_listening_callback:
        stop_listening_callback(wait_for_stop=False)
    cap.release()
    cv2.destroyAllWindows()
    gc.collect()  # 最後にも念のためメモリ開放

    gc.collect()

if __name__ == "__main__":
    main()