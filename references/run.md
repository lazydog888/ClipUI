# 命令與輸入

需求：Python 3.10+、FFmpeg（含 libx264）、`requirements.txt` 的三個套件（numpy、scipy、opencv-python-headless；OpenCV 4.11 以上四角較準，舊版會退回外接矩形）。只用 CPU，不需要顯卡。Windows、macOS、Linux 都從本資料夾執行（系統把 Python 叫做 python3 就替換命令）。一次一鏡：會把工作片段影格載入記憶體，長片先拆鏡。素材在本機讀取，不用模型 API。若 Windows 的 OpenCV 讀不到中文影片路徑，先複製到簡短的英數工作路徑再跑。

## 環境：有就用，沒有才建

依序檢查，前一步成立就停：

1. **本資料夾已有 `.venv`**：直接用 `.venv\Scripts\python.exe`（macOS／Linux：`.venv/bin/python`）。
2. **使用者現有的 Python 已經裝好三個套件**：直接用，不另外建環境。檢查方式：

       python -c "import sys, numpy, scipy, cv2; print(sys.version.split()[0], numpy.__version__, scipy.__version__, cv2.__version__)"

   版本要符合：Python 3.10+、numpy 1.24+、scipy 1.10+、OpenCV 4.8+。印得出來而且版本夠，就用這個 Python。
3. **有 Python 3.10+，但缺套件或版本太舊**：用它建一個 `.venv` 再裝套件，不重裝 Python，也不動使用者原本的 Python（以免影響他其他專案）。約 340 MB：

       python -m venv .venv
       .venv\Scripts\python.exe -m pip install -r requirements.txt

   使用者明確說要裝進現有的 Python，才改用 `python -m pip install -r requirements.txt`。
4. **沒有 Python**：先問使用者同意，再安裝 Python 3.12，然後做第 3 步。
   - Windows：`winget install Python.Python.3.12`
   - macOS：`brew install python@3.12`
   - 或從 python.org 下載。

FFmpeg 另外檢查：`ffmpeg -version` 印得出版本就好。沒有的話，先問使用者同意再裝：
- Windows：`winget install Gyan.FFmpeg`
- macOS：`brew install ffmpeg`
- Linux：`sudo apt install ffmpeg`

之後所有指令的 `python`，都換成上面選定的那個 Python 的**完整路徑**：agent 的終端機不一定保留 activate 的狀態。

安裝完成後驗證：

    python scripts/test_suite.py     （全部 OK 代表安裝完成）

最簡單的用法（建議從這裡開始，詳見 SKILL.md）：

    python scripts/auto.py --plate raw.mp4 --ui ui.png --out-dir out/v1
    （看 out/v1/report.md，照最後一行指令跑下一輪）

影片 UI（`auto.py --ui ui.mp4`）：依時間和原片同步（影格率不同照秒數換算）。UI 比原片短時停在最後一格，比原片長時多的不用。`--ui-start 秒數` 讓 UI 從原片第幾秒開始播（負數＝跳過 UI 開頭）；`--ui-end loop` 改成重播。實際的同步方式寫在 report.md 開頭，要轉告使用者。驗收用灰色代用 UI，所以 UI 的內容和動畫不影響四角與驗收。UI 影片的中文路徑 OpenCV 讀不到時，先複製到英數路徑。

auto.py 產物：candidate.mp4（成品候選，含原片音軌）、review.mp4（左原片右結果）、report.md（報告與下一輪指令；報告、--help 和錯誤訊息都依系統語言，中文系統用中文、其他一律英文，可用 `--lang zh|en` 或環境變數 CLIPUI_LANG 固定）、reference.png（種子幀四角）、track.json（可接下面的 --track）、qa.json（逐格驗收數值）。結果分三級：PASS_AUTO_QA（全片通過，仍需原速看過）、PASS_WITH_NOTES（通過，但列出幾格只消色或可能小跳動，請看一眼）、NEEDS_REVIEW（有格段待處理）。UI 方向：手機橫拿時自動轉 90°，看得到前鏡頭挖孔或瀏海時以那端為頂端；仍顛倒時加 --ui-turn 180（或 90／270）。

進階（手動指定路由）：

    python scripts/phone_ui.py plan --request "UI有點飄，拇指邊緣泛綠又有鋸齒"
    python scripts/phone_ui.py run --actions compose --plate raw.mp4 --ui ui.png --key green --quad corners.json --reference 12 --out-dir out_initial
    python scripts/phone_ui.py run --request "拇指泛綠又有鋸齒" --plate raw.mp4 --track out_initial/candidate.track.json --ui ui.png --key green --out-dir out_hand
    python scripts/phone_ui.py run --actions geometry --plate raw.mp4 --track out_initial/candidate.track.json --key green --out-dir out_geometry
    python scripts/phone_ui.py run --actions isolate-screen --plate raw.mp4 --track out_initial/candidate.track.json --ui ui.png --key green --out-dir out_isolation

- 參考幀從 0 算。corners.json 為四個像素坐標，例如 [[200,120],[452,123],[460,675],[193,672]]。UI 正向順序 TL/TR/BR/BL。不要拿生成影片中的 UI 殘影或影像邊界當真實角。
- CLI 使用 v20 的 screen_quads（N×4×2）與可選的每幀 status／statuses／mode；fps、size=[w,h] 應與原片同工作時間軸。幀數必須相同。候選 JSON 故意用 candidate_quads；人工確認後才可另存新的 baseline，不能改名冒充已過驗收。
- [交換格式](track-contract.md) 是給其他工具的狀態契約；CLI 目前不直接讀其 frames[i].corners 格式。轉入 v20 時顯式轉換，並保留無 UI 狀態。有遮擋段走整合入口，舊 v20 獨立渲染可能忽略狀態。
- geometry、relock、audit 預設只交報告。要看幾何候選，開新資料夾並加 --ui ui.png --preview-geometry。多症狀預設用原四角做局部前景預覽，與新幾何診斷分開；同色隔離另外做。若沒有可見狀態，relock 不會猜哪段應該顯示 UI。
- --key 是原片色幕的顏色。同一 shot 若同時說綠光和藍光，確認描述是哪段及底色，或分段處理。腳本不把兩種都消掉。自然環境光與整手大面積溢色不一定能靠邊緣像素處理；沒有乾淨皮膚參考，改用人工遮罩或局部校色。
- 背景隔離目前只支援亮綠幕和可分開的同色干擾、且有幾格乾淨完整輪廓；偵測不到時回 MANUAL_REVIEW。固定門檻不是通用預設。玻璃反光與動畫是分層驗收。上面這些進階路由只渲染靜態圖；影片 UI 請用 `auto.py`（見上）。
- 輸出目錄必須不存在。plan.json 記選路，result.json 記哪些路由真的跑、哪些還待覆核：CANDIDATE 不是通過；MANUAL_REVIEW 或 INPUT_NEEDED 返回碼 2；程式錯誤返回 1。不要把覆核格交成片。音軌從原片選用並重編成 AAC，工作時間軸不變。

## 隨附驗證

    python scripts/test_suite.py

測試用程式生成的畫面檢查：手指消色／抗鋸齒不移四角，手指核心及 ROI 外不被改，連成同色的大背景不誤當螢幕，描述不清楚時不渲染。整合驗證另外用原專案的 01（幾何報告）、05（綠色手指＋鋸齒）、07（藍色手指＋鋸齒）、10（出框復原報告）、12（同色背景 158 格候選）與一段指定手動參考角的靜態 UI 合成。這只驗證選路與產物可執行，不代替新素材盲測，也不是精度保證。壓縮包不含任何原片、私有追蹤、UI 圖、專案路徑或帳號資料。
