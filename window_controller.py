# window_controller.py
import subprocess
import pyautogui
import time
import pygetwindow as gw

class WindowController:
    """
    pyautogui と pygetwindow を使用してウィンドウを制御するクラス。
    """
    def __init__(self, debug=False):
        """
        WindowControllerの初期化。
        :param debug: デバッグモードを有効にするか (詳細なログ出力)。
        """
        self.debug = debug

    def _get_window(self, title):
        """
        指定されたタイトルを持つウィンドウを取得します。
        pygetwindow を優先し、見つからない場合は pyautogui を試行します。
        """
        # pygetwindow でウィンドウを取得
        windows = gw.getWindowsWithTitle(title)
        if windows:
            if self.debug:
                print(f"[DEBUG] pygetwindow で '{title}' のウィンドウを検出しました。")
            return windows[0] # 最初のウィンドウを返す

        # pygetwindow で見つからない場合、pyautogui で試す
        try:
            
            
            if self.debug:
                print(f"[DEBUG] pygetwindow で '{title}' のウィンドウが見つかりませんでした。")
            return None # pygetwindow が見つからない場合は、この時点でNoneを返す
        except Exception as e:
            if self.debug:
                print(f"[DEBUG] pyautogui でのウィンドウ検索中にエラーが発生しました: {e}")
            return None

    def position_window(self, app_info):
        """
        指定されたアプリケーション情報を元にウィンドウを配置します。
        :param app_info: アプリケーション情報を含む辞書 (例: {"title": "vscode", "x": 768, "y": 0, "width": 1152, "height": 400})
        """
        title = app_info.get("title")
        path = app_info.get("path")
        x = app_info.get("x")
        y = app_info.get("y")
        width = app_info.get("width")
        height = app_info.get("height")

        if not all([title, path, x is not None, y is not None, width is not None, height is not None]):
            print(f"エラー: 不完全なアプリケーション情報です: {app_info}")
            return

        try:
            # アプリケーションの起動はcamera.pyで行う
            # time.sleep(5)  # 必要ならcamera.py側で待機
            win = self._get_window(title)
            if win:
                if win.isMinimized:
                    win.restore()

                if self.debug:
                    print(f"[DEBUG] '{title}' - 操作前: x={win.left}, y={win.top}, width={win.width}, height={win.height}")

                # pygetwindow で位置とサイズを設定
                win.moveTo(700, 0)  # 位置を700,0に設定
                win.resizeTo(1000, 400)  # サイズを1000x400に設定
                

                if self.debug:
                    print(f"[DEBUG] '{title}' - 操作後: x={win.left}, y={win.top}, width={win.width}, height={win.height}")
                print(f"'{title}' を配置しました。")
            else:
                print(f"エラー: '{title}' のウィンドウが見つかりませんでした。")

        except FileNotFoundError:
            print(f"エラー: '{path}' が見つかりません。パスを確認してください。")
        except Exception as e:
            print(f"ウィンドウの配置中にエラーが発生しました: {e}")

class WindowSnapper:
    """
    Windowsキー＋矢印キーでウィンドウをスナップ操作するクラス
    """
    def __init__(self, debug=False):
        self.debug = debug

    def snap(self, title, direction):
        """
        指定タイトルのウィンドウをアクティブにし、Win+矢印キーでスナップ配置する
        direction: 'left', 'right', 'up', 'down'
        """
        windows = gw.getWindowsWithTitle(title)
        if not windows:
            print(f"ウィンドウ '{title}' が見つかりません。")
            return
        win = windows[0]
        win.activate()
        time.sleep(0.5)  # アクティブ化待ち

        key_map = {
            'left': 'left',
            'right': 'right',
            'up': 'up',
            'down': 'down'
        }
        if direction in key_map:
            pyautogui.hotkey('win', key_map[direction])
            if self.debug:
                print(f"ウィンドウ '{title}' を {direction} にスナップしました。")
        else:
            print("方向は 'left', 'right', 'up', 'down' のいずれかを指定してください。")

# このファイル自体を直接実行するための簡単なテストコード (必要に応じてコメントアウトまたは削除)
# if __name__ == "__main__":
#     # 実際にはsubprocessモジュールが必要なのでインポート
#     import subprocess 
    
#     controller = WindowController(debug=True)

#     test_layout = [
#         {"path": r"C:\Windows\System32\notepad.exe", "title": "無題 - メモ帳", "x": 0, "y": 0, "width": 800, "height": 600},
#         {"path": r"C:\Windows\System32\calc.exe", "title": "電卓", "x": 800, "y": 0, "width": 400, "height": 600}
#     ]

#     print("テストレイアウトを適用します...")
#     for app_info in test_layout:
#         try:
#             subprocess.Popen(app_info["path"])
#             controller.position_window(app_info)
#             time.sleep(1) # 各アプリの起動と配置の間に少し間隔を空ける
#         except Exception as e:
#             print(f"エラー: {e}")