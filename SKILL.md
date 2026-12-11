---
name: clipui
description: ClipUI. Composite a planar phone UI (image or video) onto a green- or blue-screen phone in a video without pro software, then improve it round by round from an automatic QA report (Chinese on a Chinese system, English otherwise); also diagnose and preview targeted fixes for drifting UI, screen-key leaks, same-color background, green or blue hand spill, jagged hand mattes, and partial visibility. Use for phone-screen replacement and shot QA; not for generic video retouching or designing the UI.
---

# ClipUI：手機 UI 合成與驗收 v0.14 beta

從未合成原片判斷手機的位置與遮罩；UI 動畫或文字不是追蹤特徵。保留原片和上一次可用的合成。先做一鏡的可逆候選，再原速看過，不把試算自動升為成片。

## 預設：一鍵合成＋逐輪修正（不需要專業軟體）

適用：畫面中有手機，手機顯示綠幕或藍幕。目標不是一次通過，而是每輪看報告修正，直到可用。

**第一次使用先確認環境**：照 [run.md 的「環境」](references/run.md)依序檢查。使用者已有 Python 和三個套件就直接用，沒有才建 `.venv`；要安裝 Python 或 FFmpeg 前先問使用者。下面指令裡的 `python` 都換成選定那個 Python 的完整路徑。只用 CPU，不需要顯卡。

1. **第一輪**（不必給四角、不必指定顏色）：
   `python scripts/auto.py --plate 原片.mp4 --ui 畫面.png --out-dir 輸出/v1`
   自動判斷綠／藍幕、在每段「看得到螢幕」的片段各挑一格最完整的當種子幀並前後追蹤；看不到螢幕（翻面、出畫）的格子不貼 UI。
   UI 可以是圖，也可以是影片（螢幕錄影、動態 UI）。影片會依時間和原片同步；UI 比原片短時，預設停在 UI 最後一格。可以調整：`--ui-start 秒數` 換起點（負數＝跳過 UI 開頭），`--ui-end loop` 改成重播。
2. **看三樣東西**：`reference.png`（紅框有沒有貼著螢幕）、`review.mp4`（左原片、右結果，原速看）、`report.md`（依系統語言為中文或英文，列出自動驗收沒過的格段和原因）。
3. **下一輪**：照 `report.md` 最後的指令跑。它會加入建議的種子幀，並用 `--prev` 逐格保留驗收較好的那一版，所以不會越修越糟。重複到報告沒有問題段，或剩下的段落標明「自動無法再改善」為止。
4. 自動驗收只抓「露出綠／藍」和「UI 沒蓋在螢幕上（位置跑掉或被手擋住）」；UI 小幅滑動、反光、手指邊緣是否自然要人看。手指泛色、鋸齒、漏色再用下面的進階路由，沿用該輪的 `track.json`。
5. 自動修不好的格段（螢幕出框、整面反光、被手完全擋住）：照報告格號交給人工四角或剪掉，不要反覆重跑。

給使用者回報時：用使用者的語言（和你對話用的語言）說每段是可用、待覆核或沿用上一輪，附 `review.mp4`。UI 是影片時，`report.md` 開頭有一行同步說明，第一次交付就要主動轉告使用者（例如「UI 6 秒、原片 8 秒，最後 2 秒停在 UI 最後一格」），並說明可以換起點或改成重播。`PASS_WITH_NOTES` 要列出那幾格請使用者看；`NEEDS_REVIEW` 不能說成完成。手機橫拿時 UI 會自動轉 90°；看得到前鏡頭挖孔或瀏海時，以那端為頂端。方向仍不對時加 `--ui-turn 180`。

## 進階：從使用者的描述選路

1. 確認是哪個素材、哪個時間點、哪個底色。有多個編號（對照順序／原檔編號）先對照，不猜；同一句混合問題要拆開。用 `python scripts/phone_ui.py plan --request "…"` 取初始路由。腳本只辨識中英文症狀關鍵詞，**不是視覺診斷**。若讀片證據和詞義衝突，用 `--actions` 改路由並說明。
2. 依觀察選最少變動的路：

| 看見的現象 | 路由與判斷 |
|---|---|
| UI／字跟黑邊相對滑動 | `geometry`：獨立灰階邊緣候選＋色幕邊驗收。只在有足夠實體邊時改；不抹掉自然手晃。通過才採納候選。 |
| UI 位置正確，螢幕內或沿框有綠／藍漏色 | `screen-spill`：重做局部遮罩，保留既有四角。別把手指上的色光算成螢幕漏色。 |
| 綠色文件夾、牆等同色物件被去背吃掉 | `isolate-screen`：先找手機內、與手機位置相符的連通色幕，再限制可修改的開口。只自動處理和背景能用色度分開的亮綠幕；同色已相連、藍底或反光過重時用實體黑框／人工輪廓。 |
| 手指／拇指泛綠、泛藍（藍幕附近也可能偏紫） | `hand-green`／`hand-blue`；未指明顏色可先選 `hand-auto`，仍要指定原片底色。只處理手指與色幕交界的混色，保留自然冷暖光、紋理與手指核心。 |
| 手指邊緣鋸齒、毛邊或跳動 | `edge-aa`：用相鄰乾淨前景和色幕估次像素覆蓋，不把手指模糊一圈。確認原速下邊界沒有呼吸。可和消色一起跑；兩者都不重算四角。 |
| 翻面、完全遮擋、短暫出畫後回來 | `relock`：有可見狀態與初始追蹤才跑；保留畫外虛角。背面不畫 UI，模糊可只消色，回正面有跨幀證據才鎖，不跨不可見段硬插。 |
| 只想換螢幕，沒有故障描述 | 先用上面的 `auto.py`。`compose` 只在需要手動指定參考幀與四角時用。 |

3. 執行前讀 [指令、輸入與產物](references/run.md)。非平面變形、完全遮擋、或無法從原片判斷時，標明哪個時間要人工覆核，不反覆加強消色。
4. **驗收分開看**：原速看 UI 相對實體邊框是否滑動；原尺寸看手指遮擋和鋸齒；對原片看手機外背景與皮膚是否被改；另看遮擋、翻面、反光、動畫時序。代理分數下降或沒有綠邊都不是通過。失敗就留上次可用版，必要時將短段交人工四角／Fusion 平面追蹤／遮罩。

交付標明每段是採用、待覆核或沿用前版；多鏡優先用單一原速並排影片並標明左右與素材編號。安裝 Python 或 FFmpeg 前先問使用者；這份 beta 不公開素材、不改分享權限。
