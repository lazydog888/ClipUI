"""Deterministic symptom routing, independent of media and installed packages."""
import re, unicodedata

ACTIONS=('audit','compose','geometry','screen-spill','isolate-screen','hand-green','hand-blue','hand-auto','edge-aa','relock','manual-review')
COLOR=r'綠|绿|green|藍|蓝|blue'
HAND=r'手指|拇指|手部|指尖|手掌|finger|thumb|hand'
RULES={
 'geometry':r'(?:ui|文字|字|畫面|画面|螢幕|屏幕|介面|角點|角点).{0,12}(?:漂|飄|飘|抖|滑|晃|歪|跳|動不一致)|抖動|抖动|漂移|飄移|對位|对位|沒跟著|沒有跟著|滑動感|float|drift|wobbl|jitter|slip|track(?:ing)? (?:off|unstable)',
 'screen-spill':r'漏.{0,4}(?:綠|绿|藍|蓝)(?:光|幕|色)?|(?:綠|绿|藍|蓝)邊|一圈(?:綠|绿|藍|蓝)|(?:綠|绿|藍|蓝)幕.{0,4}(?:沒|没|不)(?:有)?(?:去|摳|抠)?(?:乾淨|干净)|露(?:出)?(?:綠|绿|藍|蓝)(?:光|幕|色)|殘(?:綠|绿|藍|蓝)|亮(?:綠|绿|藍|蓝)(?:線|邊)|(?:green|blue|key)[- ](?:leak|halo)|show(?:s|ing)? (?:the )?(?:green|blue) screen',
 'isolate-screen':r'背景.{0,12}(?:干擾|干扰|吃掉|吃[到了]|變黑|變色|被改|誤去|被去|誤鍵|也被|綠|绿|藍|蓝)|同色.{0,7}背景|(?:綠|绿|藍|蓝)色.{0,3}(?:背景|文件夾|文件夹)|background.{0,30}(?:keyed|eaten|removed|green|blue|spill)|same[- ]colou?r|background interfer',
 'edge-aa':r'鋸齒|锯齿|階梯|阶梯|硬邊|硬边|破邊|破边|毛邊|毛边|手指邊緣.{0,6}(?:碎|閃|跳)|aliased|aliasing|jagg|stair.?step|mask edge',
 'relock':r'翻面|背面|出框|出畫|出画|入畫|入画|畫外|画外|失鎖|失锁|遮住整個|off.?screen|out of frame|re.enter|relock|flips? (?:around|over)|occluded completely',
 'compose':r'合成|換(?:成)?.{0,4}(?:手機|螢幕|屏幕)(?:畫面)?|换(?:成)?.{0,4}(?:手机|屏幕)|替換|替换|貼(?:上)?ui|贴(?:上)?ui|composit|replace .*screen|screen replacement',
}
NEG=r'(?:不要|不必|不用|不需|毋須|不修|先別|先别|沒有|没有|沒|没|無|无|不再|not|no|don.t|doesn.t|without|isn.t)\s*$'
# A negation between subject and symptom ("UI 沒有抖", "背景沒有被吃掉") also cancels the match.
INNER_NEG=r'沒|没|無|无|未|不會|不会|不是|不再|\bnot\b|\bno\b|n\'t\b'
SPLIT=r'[，,。；;！!？?／/、\n]+|\bbut\b|但是|可是|只有'
def matches(p,s,inner=True):
    return any(not re.search(NEG,s[max(0,m.start()-9):m.start()]) and not (inner and re.search(INNER_NEG,m.group(),re.I)) for m in re.finditer(p,s,re.I))

def plan(text):
    s=unicodedata.normalize('NFKC',text).lower()
    # A slash between colors can share the same subject, e.g. 手指綠光/藍光.
    s=re.sub(r'((?:'+HAND+r')[^，,。；;！!？?]{0,16}?)(?:/|／)(\s*(?:綠|绿|藍|蓝|green|blue))',r'\1和\2',s)
    segs=[x.strip() for x in re.split(SPLIT,s) if x.strip()]
    # "UI 不抖" must not feed the generic 抖動 rule.
    segs=[re.sub(r'((?:ui|螢幕|屏幕|文字)\s*)(?:完全)?(?:不|沒|没)(?:會|会)?(?:抖動?|飄|漂|滑)','',x) for x in segs]
    tasks=set()
    for seg in segs:
        seen=set()
        for k,p in RULES.items():
            # screen-spill phrases such as 綠幕沒去乾淨 contain a negation that is the symptom itself
            if matches(p,seg,inner=k!='screen-spill'):seen.add(k)
        if re.search(r'不要(?:重追|重跑追蹤|動追蹤|動四角)|不(?:要)?(?:重跑|改|重做)追蹤|keep (?:the )?track|do not retrack',seg):
            seen.discard('geometry')
        if re.search(HAND,seg):
            g=matches(r'(?:偏|沾|泛|漏|有|吃|染|溢)?(?:綠|绿)(?:光|色|幕)?|green',seg)
            b=matches(r'(?:偏|沾|泛|漏|有|吃|染|溢)?(?:藍|蓝)(?:光|色|幕)?|blue',seg)
            if g or b:
                seen.update(['hand-green'] if g else [])
                seen.update(['hand-blue'] if b else [])
                if not re.search(r'(?:螢幕|屏幕|screen).{0,12}(?:漏|殘|leak)',seg):seen.discard('screen-spill')
            elif matches(r'色溢|溢色|偏色|染色|變紫|变紫|紫色|spill|tint|purple',seg):
                seen.add('hand-auto')
        tasks.update(seen)
    # Color spill in a hand and plate color are separate. Do not silently key both colors from one plate.
    if tasks-{'compose'}:tasks.discard('compose')
    lock=re.search(r'不要(?:重追|重跑追蹤|動追蹤|動四角)|不(?:要)?(?:重跑|改|重做)追蹤|keep (?:the )?track|do not retrack',s)
    warnings=[]
    if lock and 'geometry' in tasks:
        tasks.discard('geometry');tasks.add('audit');warnings.append('Existing pose explicitly locked; geometry measurement only.')
    if {'hand-green','hand-blue'}<=tasks:
        warnings.append('Both spill colors requested; select the actual plate key per shot. Never auto-neutralize both.')
    if not tasks:tasks={'manual-review'};warnings.append('No supported symptom was clear; request a timestamp or compare raw and composite.')
    return dict(actions=[a for a in ACTIONS if a in tasks],warnings=warnings,request=text,lock_geometry=bool(lock))
