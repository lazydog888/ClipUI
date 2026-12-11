# ClipUI

**English** | [繁體中文](README.zh-TW.md)

**Let an AI agent composite your UI onto the phone screen in a video**: a green- or blue-screen phone, no VFX software needed.

https://github.com/user-attachments/assets/dc5fb6a1-07dc-4fbe-be0a-a2dedc0ecb58

[Watch the comparison video (21 s)](docs/demo.mp4)

## What it is

People making AI videos often need a phone screen to show something. Learning After Effects, Nuke or Blender just for that is not worth it. ClipUI is a skill for AI agents:

- **You give it**: a clip of a phone whose screen is green or blue, plus the UI to show (an image or a video).
- **The agent**:
  - finds the screen corners and tracks them frame by frame;
  - keys the screen and composites the UI, keeping finger occlusion and glass reflections;
  - checks its own result and refines it round by round from an automatic QA report.
- **You**: review the result and describe problems in plain words ("the UI shakes around 3 s", "no reflections"); the agent adjusts.

ClipUI only **tracks and composites**. It does not design the UI.

## Supported AI agents

All three use the same `SKILL.md` and the same Python commands:

| Agent | Install location | Status |
|---|---|---|
| Claude Code | `~/.claude/skills/clipui/` | Verified |
| Codex CLI | `~/.agents/skills/clipui/` | Same format, not yet tested end to end |
| Antigravity (Gemini) | `~/.agents/skills/clipui/` | Same format, not yet tested end to end |

## Install

```
git clone https://github.com/lazydog888/ClipUI ~/.agents/skills/clipui
```

For Claude Code, clone into `~/.claude/skills/clipui` instead. You can also keep one copy and link it into the other location with a directory junction or symlink.

On first use the agent checks the environment following [references/run.md](references/run.md):
- **You already have Python 3.10+ with numpy, scipy and opencv** → used as is, nothing installed.
- **Python is there but packages are missing** → a local `.venv` is created (about 340 MB); your existing Python is left untouched.
- **No Python or no FFmpeg** → the agent asks you before installing.

CPU only; no graphics card needed.

## Usage

Just tell your agent, for example:

> Composite `ui.png` onto the phone screen in `clip.mp4`

Or run it yourself:

```
python scripts/auto.py --plate clip.mp4 --ui ui.png --out-dir out/v1
```

- **The UI can be an image or a video** (a screen recording, an animated UI).
  - A video UI is synced to the clip by time.
  - If the UI is shorter than the clip, it holds its last frame by default.
  - `--ui-start SECONDS`: change where the UI starts.
  - `--ui-end loop`: loop it instead.
- **Outputs**:
  - `candidate.mp4`: the result, with the original audio.
  - `review.mp4`: original on the left, result on the right, for checking.
  - `report.md`: the QA report; its last line is the command for the next round.
    - The report, `--help` and error messages follow your system language: Chinese on a Chinese system (Traditional or Simplified locale), English on every other.
    - Optional: force a language with `--lang en` or `--lang zh`, or the environment variable `CLIPUI_LANG=en`.

## Limitations (beta)

- When the report suggests marking corners by hand, there is no built-in marking tool yet (planned).
- These cases are still hard:
  - a phone lying flat with half the screen washed out by a reflection;
  - a thumb splitting the screen in two;
  - depth of field in defocused shots (the UI stays sharper than the scene);
  - fingertips lit green by the screen.
- The skill instructions (`SKILL.md`) are in Traditional Chinese for now; the QA report is in Chinese or English.

## License

Copyright Framebound (lazydog888). You may use ClipUI under either of two licenses ([LICENSE.md](LICENSE.md)):

| Who | License | Cost |
|---|---|---|
| Personal use, students, noncommercial organizations | [PolyForm Noncommercial 1.0.0](LICENSE-NONCOMMERCIAL.md) | Free |
| Companies with fewer than 100 people (employees and contractors) **and** less than USD 1,000,000 revenue in the prior tax year, including freelancers and one-person studios | [PolyForm Small Business 1.0.0](LICENSE-SMALL-BUSINESS.md) | Free, commercial use allowed |
| Larger companies | Neither applies | A separate commercial license is required |

- The revenue threshold is in 2019 dollars, adjusted for US inflation (CPI-U).
- For a commercial license, open an [issue](https://github.com/lazydog888/ClipUI/issues) titled "Commercial license".
