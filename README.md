# ClipUI

**讓 AI agent 幫你把 UI 合成到影片裡的手機螢幕上**：綠幕／藍幕手機、不用專業影視軟體。
（English below.）

![左：原片　右：ClipUI 自動合成（動態 UI）](docs/demo.jpg)

[看對照影片（21 秒）](docs/demo.mp4)

## 這是什麼

做 AI 影片的人常常需要「手機螢幕上顯示某個畫面」，但為了這一個功能去學 After Effects、Nuke 或 Blender 不划算。ClipUI 是一個給 AI agent 用的 skill：

- **你只要給**：一段手機螢幕是綠幕或藍幕的影片，加上你要顯示的 UI（圖片或影片）。
- **agent 會**：自動找出螢幕四角、逐格追蹤、去背、貼上 UI，保留手指遮擋和玻璃反光，再自己驗收、照報告一輪輪修正。
- **你負責**：看成品，用一般的話說哪裡不對（「3 秒左右 UI 在抖」「不要反光」），agent 會照著調整。

ClipUI 只負責**追蹤與合成**，不負責設計 UI。

## 支援的 AI agent

三家都使用同一份 `SKILL.md` 和同一組 Python 指令：

| Agent | 安裝位置 | 狀態 |
|---|---|---|
| Claude Code | `~/.claude/skills/clipui/` | 已驗證 |
| Codex CLI | `~/.agents/skills/clipui/` | 格式相容，尚未實測 |
| Antigravity（Gemini） | `~/.agents/skills/clipui/` | 格式相容，尚未實測 |

## 安裝

```
git clone https://github.com/lazydog888/ClipUI ~/.agents/skills/clipui
```

Claude Code 請改放到 `~/.claude/skills/clipui`。也可以只放一份，再用目錄連結（junction／symlink）掛到另一個位置。

第一次使用時，agent 會照 [references/run.md](references/run.md) 檢查環境：
- **你已經有 Python 3.10+ 和 numpy、scipy、opencv** → 直接用，不另外安裝。
- **有 Python 但缺套件** → 建一個 `.venv`，約 340 MB，不會動到你原本的 Python。
- **沒有 Python 或 FFmpeg** → agent 會先問你同意，再安裝。

只用 CPU，不需要顯卡。

## 使用

直接跟 agent 說，例如：

> 把 `ui.png` 合成到 `clip.mp4` 的手機螢幕上

也可以自己下指令：

```
python scripts/auto.py --plate clip.mp4 --ui ui.png --out-dir out/v1
```

- **UI 可以是圖片，也可以是影片**（螢幕錄影、動態 UI）。
  - 影片依時間和原片同步。
  - UI 比原片短時，預設停在 UI 最後一格。
  - `--ui-start 秒數`：換 UI 的起點。
  - `--ui-end loop`：改成重播。
- **輸出**：
  - `candidate.mp4`：成品，含原片音軌。
  - `review.mp4`：左原片、右成品，方便檢查。
  - `report.md`：中文驗收報告，最後一行是下一輪的指令。

## 目前的限制（beta）

- 報告建議「交人工四角」的格段，目前還沒有內建標點工具（規劃中）。
- 這些情況較難處理：
  - 手機平放且半邊螢幕被反光洗白；
  - 拇指把螢幕切成兩半；
  - 失焦鏡頭的景深（UI 會比畫面銳利）；
  - 被螢幕照綠的指腹。
- 報告和 skill 說明目前是中文。

## 授權

Copyright Framebound (lazydog888)。以下兩份授權任選一份適用（[LICENSE.md](LICENSE.md)）：

| 誰 | 適用條文 | 費用 |
|---|---|---|
| 個人用途、學生、非營利組織 | [PolyForm Noncommercial 1.0.0](LICENSE-NONCOMMERCIAL.md) | 免費 |
| 員工與外包合計少於 100 人，**而且**上一年營收低於 100 萬美元的公司（包含一人接案、個人工作室） | [PolyForm Small Business 1.0.0](LICENSE-SMALL-BUSINESS.md) | 免費，可以商用 |
| 超過上面規模的公司 | 兩份都不適用 | 需要另外取得商業授權 |

- 營收門檻以 2019 年幣值計，隨美國物價指數調整。
- 商業授權洽詢：請在 [Issues](https://github.com/lazydog888/ClipUI/issues) 開一則標題為「Commercial license」的留言。

---

## English

**ClipUI lets an AI agent composite your UI onto a green- or blue-screen phone in a video, with no VFX software.**

- **You give it**: a clip of a phone whose screen is green or blue, plus the UI to show (an image or a video).
- **The agent then**:
  - finds and tracks the screen corners;
  - keys the screen and composites the UI, keeping finger occlusion and glass reflections;
  - checks its own result and refines it round by round from an automatic QA report.
- **You**: review the result and describe problems in plain words; the agent adjusts.
- **Scope**: ClipUI only tracks and composites. It does not design the UI.

**Agents**: one shared `SKILL.md` works with Claude Code (`~/.claude/skills/clipui/`, verified), Codex CLI and Antigravity (`~/.agents/skills/clipui/`, same format, not yet tested end to end).

**Install**: clone the repo into the skills folder.
- If you already have Python 3.10+ with numpy, scipy and opencv, ClipUI uses it as is.
- If packages are missing, it creates a local `.venv` (about 340 MB).
- See [references/run.md](references/run.md). CPU only.

**Usage**:
- Tell your agent: "composite ui.png onto the phone in clip.mp4".
- Or run: `python scripts/auto.py --plate clip.mp4 --ui ui.png --out-dir out/v1`.
- A video UI is synced to the clip by time and holds its last frame by default. Use `--ui-start` to change where it starts and `--ui-end loop` to loop it.

**Status**: beta. The QA reports and skill instructions are in Traditional Chinese.

**License**: your choice of [PolyForm Noncommercial 1.0.0](LICENSE-NONCOMMERCIAL.md) or [PolyForm Small Business 1.0.0](LICENSE-SMALL-BUSINESS.md); see [LICENSE.md](LICENSE.md). Copyright Framebound (lazydog888).
- Personal, student and noncommercial use: free.
- Companies (including freelancers and one-person studios) with fewer than 100 people and less than USD 1,000,000 (2019, inflation-adjusted) revenue in the prior tax year: free, including commercial use.
- Larger companies need a commercial license: open an [issue](https://github.com/lazydog888/ClipUI/issues) titled "Commercial license".
