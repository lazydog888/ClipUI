"""Language of report.md: Chinese for a Chinese system language, English for every other language.

Order: an explicit choice (--lang, or the CLIPUI_LANG environment variable), then the locale environment variables
(LANGUAGE, LC_ALL, LC_MESSAGES, LANG, as gettext reads them), then the OS display language (Windows: the user UI
language; macOS: AppleLanguages). 'C'/'POSIX' and unset values say nothing about the user and are skipped.
Anything not Chinese, or nothing found at all, gives English.
"""
import os, subprocess, sys

CHOICES = ('auto', 'zh', 'en')

def _is_zh(tag):
    """'zh_TW.UTF-8', 'zh-Hant', 'zh_CN', 'Chinese (Traditional)_Taiwan' → True."""
    t = tag.strip().lower()
    return t.startswith('zh') or t.startswith('chinese')

def _meaningful(tag):
    t = (tag or '').strip().split('.')[0].lower()
    return bool(t) and t not in ('c', 'posix')

def _os_language():
    if sys.platform == 'win32':
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return 'zh' if lang_id & 0x3ff == 0x04 else 'en'   # LANG_CHINESE = 0x04 (all Chinese variants)
        except Exception:
            return None
    if sys.platform == 'darwin':
        try:
            out = subprocess.run(['defaults', 'read', '-g', 'AppleLanguages'], capture_output=True, text=True, timeout=2).stdout
            first = next((x.strip(' "\t,') for x in out.splitlines() if x.strip(' "\t,()')), '')
            return first or None
        except Exception:
            return None
    return None

def detect(choice=None, env=None):
    """'zh' or 'en'. choice: 'zh', 'en', 'auto' or None (None/'auto' → CLIPUI_LANG, then the system language)."""
    env = os.environ if env is None else env
    for c in (choice, env.get('CLIPUI_LANG')):
        c = (c or '').strip().lower()
        if c in ('zh', 'en'): return c
        if c and c != 'auto': return 'zh' if _is_zh(c) else 'en'
    for var in ('LANGUAGE', 'LC_ALL', 'LC_MESSAGES', 'LANG'):
        v = (env.get(var) or '').split(':')[0]
        if _meaningful(v): return 'zh' if _is_zh(v) else 'en'
    tag = _os_language()
    return 'zh' if tag and _is_zh(tag) else 'en'
