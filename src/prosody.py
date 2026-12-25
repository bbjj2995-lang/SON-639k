"""双韵书（平水韵 + 中华新韵）格律引擎、唐诗实证平仄消歧、意象域标注与 Best-of-N 重排器。"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import zhconv
from pypinyin import Style, pinyin

# ── 词表头部 17 个特殊与结构控制 Token ──
SPECIAL_TOKENS = [
    "<PAD>",   # 0
    "<BOS>",   # 1
    "<EOS>",   # 2
    "<UNK>",   # 3
    "<五绝>",  # 4
    "<七绝>",  # 5
    "<五律>",  # 6
    "<七律>",  # 7
    "<山水>",  # 8
    "<边塞>",  # 9
    "<思乡>",  # 10
    "<送别>",  # 11
    "<春景>",  # 12
    "<秋思>",  # 13
    "<怀古>",  # 14
    "<闲适>",  # 15
    "<自如>",  # 16
]

FORM_TO_TOKEN = {
    (4, 5): "<五绝>",
    (4, 7): "<七绝>",
    (8, 5): "<五律>",
    (8, 7): "<七律>",
}

TOKEN_TO_FORM = {
    "<五绝>": (4, 5),
    "<七绝>": (4, 7),
    "<五律>": (8, 5),
    "<七律>": (8, 7),
}

THEME_KEYWORDS: Dict[str, str] = {
    "<边塞>": "塞沙军马剑羌胡烽旗战弓戍漠虏关兵营鼓铁甲鞍刀猎骑城雪瀚海玉门凉州阴山单于",
    "<送别>": "别送君离歧路亭舟帆杯酒柳挥泪握手相逢远行征程孤帆芳草长亭渡口执手辞阳关",
    "<思乡>": "乡客归家梦夜书愁故园千里羁旅孤灯游子洛阳长安旧山沧海他乡明月家书尺素魂",
    "<春景>": "春花柳莺燕桃红芳绿蝶枝暖晴草杏梨韶光东风细雨杨花新燕紫燕啼莺春水春山落花",
    "<秋思>": "秋霜叶菊寒露残砧雁悲萧疏冷暮西风落木黄花白露秋风秋月梧桐寒蝉清秋枫叶芦花",
    "<怀古>": "古汉秦宫王帝殿陵朝旧台昔兴亡荒吴越楚晋隋唐霸业千年六朝铜雀金陵姑苏歌舞遗迹",
    "<闲适>": "闲茶琴僧寺禅卧眠钓幽静村田柴扉园竹杖茅斋棋鹤白云清泉山居野老渔父农桑松风",
    "<山水>": "山水云峰溪泉松石竹潭涧烟林苔瀑崖峡江海波潮湖洲渚岛岩壑碧翠苍岚晴川孤山澄江",
}

# 平水韵平声三十韵标准顺序（ID: 1..30）
PINGSHUI_EVEN_NAMES = [
    "上平一东", "上平二冬", "上平三江", "上平四支", "上平五微",
    "上平六鱼", "上平七虞", "上平八齐", "上平九佳", "上平十灰",
    "上平十一真", "上平十二文", "上平十三元", "上平十四寒", "上平十五删",
    "下平一先", "下平二萧", "下平三肴", "下平四豪", "下平五歌",
    "下平六麻", "下平七阳", "下平八庚", "下平九青", "下平十蒸",
    "下平十一尤", "下平十二侵", "下平十三覃", "下平十四盐", "下平十五咸",
]

# 中华新韵十四韵（ID: 1..14）
XINYUN_NAMES = [
    "一麻", "二波", "三皆", "四开", "五微", "六豪", "七尤",
    "八寒", "九文", "十唐", "十一庚", "十二齐", "十三支", "十四姑",
]

# 粗粒度古诗常见词性表（用于律诗颔联/颈联对仗软引导：1名 2动 3形/色 4数/时 5方/代/虚）
POS_NUM_TIME = set("一二三四五六七八九十百千万半双孤独千秋万古今昔朝暮早晚夜晓春秋冬夏年岁日时")
POS_COLOR_ADJ = set("青白红黄绿紫碧翠丹苍素朱玄金玉明暗寒暖冷清幽静深浅高低远近长短新旧老残空满孤闲愁悲欢芳香微轻重疏密平阔危斜细淡浓晴湿荒凉凄寂杳渺茫")
POS_DIR_FUNC = set("上下中内外东西南北前后左右间里边畔头底旁何谁岂莫不无未非休勿应须可欲能堪肯还又亦犹更自空徒但唯只已曾常皆共与向从在如似若为因由当临到")
POS_VERB = set("来去归行飞落开吹流看望见闻知思忆逢别送留坐卧眠立倚登临入出回转过随逐寻访听吟歌舞笑啼泣饮醉酌携持把拂摇动生发成作化起收掩闭隔连绕接映照垂悬泛渡泊宿住辞报寄问怜惜爱恨惊疑觉识解罢休待迎追拂沾湿侵满拥破")

# 小模型最易滥用的高频万金油双字套话（重排时若一首诗扎堆出现 >=2 个则扣分去 AI 味）
CLICHE_BIGRAMS = [
    "不知", "何处", "万里", "白首", "人间", "春风", "青山", "明月",
    "相思", "秋风", "不可", "今日", "故人", "如此", "不见", "无人",
    "白日", "千里", "不得", "空令", "如今", "自此",
]


def _classify_xinyun_final(py_no_tone: str, raw_final: str) -> int:
    """将现代汉语拼音韵母映射到中华新韵十四韵 (1..14)。"""
    if py_no_tone in ("zhi", "chi", "shi", "ri", "zi", "ci", "si", "er"):
        return 13  # 十三支
    f = raw_final
    if f in ("a", "ia", "ua"):
        return 1   # 一麻
    if f in ("o", "e", "uo"):
        return 2   # 二波
    if f in ("ie", "ue", "ve", "üe"):
        return 3   # 三皆
    if f in ("ai", "uai"):
        return 4   # 四开
    if f in ("ei", "ui", "uei"):
        return 5   # 五微
    if f in ("ao", "iao"):
        return 6   # 六豪
    if f in ("ou", "iu", "iou"):
        return 7   # 七尤
    if f in ("an", "ian", "uan", "van", "üan"):
        return 8   # 八寒
    if f in ("en", "in", "un", "uen", "vn", "ün"):
        return 9   # 九文
    if f in ("ang", "iang", "uang"):
        return 10  # 十唐
    if f in ("eng", "ing", "ong", "iong", "ueng"):
        return 11  # 十一庚
    if f in ("i", "v", "ü"):
        return 12  # 十二齐
    if f in ("u",):
        return 14  # 十四姑
    return 0


def get_xinyun_info(ch: str) -> Tuple[int, int]:
    """返回单字的现代新韵 (tone_mask, xinyun_rhyme_id)。tone_mask: bit0=平, bit1=仄。"""
    pys = pinyin(ch, style=Style.TONE3, heteronym=True)
    finals = pinyin(ch, style=Style.FINALS, heteronym=True)
    if not pys or not pys[0]:
        return 3, 0
    t_mask = 0
    rhyme_id = 0
    for idx, p in enumerate(pys[0]):
        tone_char = p[-1] if p and p[-1].isdigit() else "0"
        base = p[:-1] if tone_char != "0" else p
        fin = finals[0][idx] if idx < len(finals[0]) else ""
        if tone_char in ("1", "2"):
            t_mask |= 1
            if rhyme_id == 0:
                rhyme_id = _classify_xinyun_final(base, fin)
        elif tone_char in ("3", "4"):
            t_mask |= 2
    if t_mask == 0:
        t_mask = 3
    return t_mask, rhyme_id


def get_coarse_pos(ch: str) -> int:
    """返回单字粗词性编码 (1..5)，用于律诗对仗引导。"""
    if ch in POS_NUM_TIME:
        return 4
    if ch in POS_DIR_FUNC:
        return 5
    if ch in POS_COLOR_ADJ:
        return 3
    if ch in POS_VERB:
        return 2
    return 1  # 默认意象名词


def classify_theme(poem_text: str, title: str = "") -> str:
    """根据题目与正文意象密度判定八大意象域。"""
    combined = title + poem_text
    best_theme = "<山水>"
    best_score = 0.0
    for theme, kw_str in THEME_KEYWORDS.items():
        score = sum(2.0 if c in title else 0.0 for c in combined if c in kw_str)
        score += sum(1.0 for c in poem_text if c in kw_str)
        if theme == "<山水>":
            score *= 0.92
        if score > best_score:
            best_score = score
            best_theme = theme
    return best_theme if best_score >= 1.5 else "<山水>"


def load_raw_pingshui(pingshui_path: Path) -> Tuple[Dict[str, int], Dict[str, List[int]]]:
    """加载《平水韵》106 韵字表（并补齐开源表中下平一先缺失的韵目首字“先”等常见字）。

    返回:
      - raw_tone[ch]: bit0=平, bit1=仄
      - even_rhymes[ch]: 该字所属的平声韵部 ID 列表 (1..30)
    """
    data = json.loads(pingshui_path.read_text(encoding="utf-8"))
    if "一先" in data.get("下平声部", {}):
        extra_xian = list("先前千阡笺天坚肩贤弦烟莲怜田年颠牵妍眠渊边玄泉迁仙鲜钱然延禅蝉连篇绵全宣穿川缘船鞭专圆乾权传焉")
        data["下平声部"]["一先"] = extra_xian + data["下平声部"]["一先"]
    raw_tone: Dict[str, int] = defaultdict(int)
    even_rhymes: Dict[str, List[int]] = defaultdict(list)

    rhyme_idx = 0
    for sec in ("上平声部", "下平声部"):
        for rname, chars in data[sec].items():
            rhyme_idx += 1
            for ch in chars:
                sc = zhconv.convert(ch, "zh-cn")
                for c in (ch, sc):
                    raw_tone[c] |= 1
                    if rhyme_idx not in even_rhymes[c]:
                        even_rhymes[c].append(rhyme_idx)

    for sec in ("上声部", "去声部", "入声部"):
        for _, chars in data[sec].items():
            for ch in chars:
                sc = zhconv.convert(ch, "zh-cn")
                for c in (ch, sc):
                    raw_tone[c] |= 2

    return dict(raw_tone), dict(even_rhymes)


# ── 近体诗四大格律定式模板 ──
# 符号含义: 'P'=必平, 'Z'=必仄, 'p'=可平可仄(本平), 'z'=可平可仄(本仄), 'R'=入平韵(必平且同韵部)
FIVE_CLAUSES = {
    "a": "zZPPZ",  # 仄仄平平仄（防三仄尾/三平调）
    "A": "zZZPR",  # 仄仄仄平平（第3字锁仄防三平调）
    "b": "pPPZZ",  # 平平平仄仄（第3字锁平防三仄尾）
    "B": "PPzZR",  # 平平仄仄平（第1字锁平防孤平）
}

SEVEN_CLAUSES = {
    "a": "pPzZPPZ",  # 平平仄仄平平仄
    "A": "pPzZZPR",  # 平平仄仄仄平平（第5字锁仄防三平调）
    "b": "zZpPPZZ",  # 仄仄平平平仄仄（第5字锁平防三仄尾）
    "B": "zZPPzZR",  # 仄仄平平仄仄平（第3字锁平防孤平）
}

# 四种定式句序: 0=仄起不入韵, 1=仄起入韵, 2=平起不入韵, 3=平起入韵 (七言首句平仄名称相反但句型代号一致)
PATTERN_SEQUENCES_4 = [
    ["a", "B", "b", "A"],
    ["A", "B", "b", "A"],
    ["b", "A", "a", "B"],
    ["B", "A", "a", "B"],
]

PATTERN_SEQUENCES_8 = [
    ["a", "B", "b", "A", "a", "B", "b", "A"],
    ["A", "B", "b", "A", "a", "B", "b", "A"],
    ["b", "A", "a", "B", "b", "A", "a", "B"],
    ["B", "A", "a", "B", "b", "A", "a", "B"],
]


def get_form_patterns(n_lines: int, line_len: int) -> List[List[str]]:
    clause_map = FIVE_CLAUSES if line_len == 5 else SEVEN_CLAUSES
    seqs = PATTERN_SEQUENCES_4 if n_lines == 4 else PATTERN_SEQUENCES_8
    return [[clause_map[k] for k in seq] for seq in seqs]


def split_poem_clauses(text: str) -> Optional[List[str]]:
    """将标准排版的绝句/律诗拆分为 4 或 8 个单句（纯汉字）。"""
    paras = [p.strip() for p in text.strip().split("\n") if p.strip()]
    if len(paras) not in (2, 4):
        return None
    clauses: List[str] = []
    for p in paras:
        if not p.endswith("。") or "，" not in p:
            return None
        parts = p[:-1].split("，")
        if len(parts) != 2:
            return None
        clauses.extend(parts)
    lens = {len(c) for c in clauses}
    if len(lens) != 1 or next(iter(lens)) not in (5, 7):
        return None
    return clauses


def calibrate_empirical_tones(
    clauses_list: List[List[str]],
    raw_tone: Dict[str, int],
    even_rhymes: Dict[str, List[int]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """利用全唐诗刚性声律位（韵脚位、非韵句尾及二四六对立位）消除冷僻异读假多音。

    返回:
      - strict_tone[ch]: 1(纯平), 2(纯仄), 3(真平仄双通)
      - primary_rhyme[ch]: 最常用的主平水韵部 ID (0 表示仄声字不入平韵)
    """
    even_hits: Counter = Counter()
    oblique_hits: Counter = Counter()
    rhyme_pair_hits: Dict[str, Counter] = defaultdict(Counter)

    for clauses in clauses_list:
        n_lines = len(clauses)
        L = len(clauses[0])
        # 偶句末字在近体诗中 99% 为平声韵脚；第 3、(5、7) 句末字为仄声
        even_end_chars = [clauses[i][-1] for i in range(1, n_lines, 2)]
        odd_nonrhyme_chars = [clauses[i][-1] for i in range(2, n_lines, 2)]

        # 统计同首诗韵脚共现韵部，从而精确定位多音韵字的主韵部
        common_rhymes = None
        for ch in even_end_chars:
            rs = set(even_rhymes.get(ch, []))
            if rs:
                common_rhymes = rs if common_rhymes is None else (common_rhymes & rs)
        if not common_rhymes:
            continue

        chosen_r = min(common_rhymes)
        for ch in even_end_chars:
            even_hits[ch] += 2
            rhyme_pair_hits[ch][chosen_r] += 1
        for ch in odd_nonrhyme_chars:
            oblique_hits[ch] += 2

        # 根据第 2 句（必为 B 或 A）的第 2 字与第 4 字推断整首诗二四六刚性平仄
        # 注意：在近体诗中，每句第 2 字与第 4 字平仄必定相反；同联上下句第 2 字平仄必定相反！
        c1_p2 = raw_tone.get(clauses[1][1], 3)
        if c1_p2 in (1, 2):
            # clauses[1] 是第 2 句：若第 2 字为平(1)，则是 B 句 (平平仄仄平 / 仄仄平平仄仄平?)
            # 统一用刚性节点：5言看 index 1, 3；7言看 index 1, 3, 5（交替反转！）
            for li, cl in enumerate(clauses):
                # 同联（0-1, 2-3, 4-5, 6-7）上下句二四六相反；邻联（1-2, 3-4, 5-6）相粘相同！
                # 以 li=1 为基准: li=0 相反, li=1 基准, li=2 相同, li=3 相反, li=4 相反, li=5 基准, li=6 相同, li=7 相反
                same_as_l1 = li in (1, 2, 5, 6)
                t_pos1 = c1_p2 if same_as_l1 else (3 - c1_p2)
                key_positions = [1, 3] if L == 5 else [1, 3, 5]
                cur_t = t_pos1
                for kp in key_positions:
                    if cur_t == 1:
                        even_hits[cl[kp]] += 1
                    else:
                        oblique_hits[cl[kp]] += 1
                    cur_t = 3 - cur_t

    strict_tone: Dict[str, int] = {}
    primary_rhyme: Dict[str, int] = {}

    all_chars = set(raw_tone.keys()) | set(even_hits.keys()) | set(oblique_hits.keys())
    for ch in all_chars:
        rt = raw_tone.get(ch, 0)
        if rt == 0:
            rt, _ = get_xinyun_info(ch)
        eh = even_hits[ch]
        oh = oblique_hits[ch]
        total = eh + oh
        if rt in (1, 2):
            st = rt
        else:
            # 双栖字实证消歧：消除类似“风(fèng)”“山”“花”等古韵书冷僻异读
            if total >= 12:
                ratio_even = eh / total
                if ratio_even >= 0.86:
                    st = 1
                elif ratio_even <= 0.14:
                    st = 2
                else:
                    st = 3
            else:
                # 低频双栖字用现代常用音主调收敛
                xt, _ = get_xinyun_info(ch)
                st = xt if xt in (1, 2) else 3

        strict_tone[ch] = st
        if st & 1:
            if ch in rhyme_pair_hits and rhyme_pair_hits[ch]:
                primary_rhyme[ch] = rhyme_pair_hits[ch].most_common(1)[0][0]
            elif ch in even_rhymes and even_rhymes[ch]:
                primary_rhyme[ch] = even_rhymes[ch][0]
            else:
                primary_rhyme[ch] = 0
        else:
            primary_rhyme[ch] = 0

    return strict_tone, primary_rhyme


def check_poem_prosody_score(
    clauses: List[str],
    strict_tone: Dict[str, int],
    even_rhymes: Dict[str, List[int]],
) -> Tuple[float, int]:
    """评估一首候选诗对近体诗平水韵格律的契合分 (0.0 ~ 1.0) 及最佳定式 ID (0..3)。"""
    n_lines = len(clauses)
    L = len(clauses[0])

    # 1. 检查偶句平水韵押韵（近体诗铁律：偶句必须押同一平水韵部，且不重韵）
    even_ends = [clauses[i][-1] for i in range(1, n_lines, 2)]
    if len(set(even_ends)) < len(even_ends):
        return 0.0, 0  # 重韵直接淘汰

    common_r = None
    for ch in even_ends:
        rs = set(even_rhymes.get(ch, []))
        if not rs:
            return 0.0, 0
        common_r = rs if common_r is None else (common_r & rs)
    if not common_r:
        return 0.0, 0  # 出韵或押仄韵（古风绝句），在格律近体诗训练集中剔除

    # 2. 匹配四大平仄定式，计算二四六与句尾刚性位命中率
    patterns = get_form_patterns(n_lines, L)
    best_score = 0.0
    best_pat = 0
    for pid, pat_lines in enumerate(patterns):
        ok = 0
        must = 0
        for cl, pl in zip(clauses, pat_lines):
            for ch, rule in zip(cl, pl):
                if rule in ("p", "z"):
                    continue
                must += 1
                t = strict_tone.get(ch, 3)
                if rule in ("P", "R") and (t & 1):
                    ok += 1
                elif rule == "Z" and (t & 2):
                    ok += 1
        sc = ok / max(must, 1)
        if sc > best_score:
            best_score = sc
            best_pat = pid
    return best_score, best_pat


def build_clean_corpus_and_lexicon(
    data_root: Path,
    vocab_size: int = 3055,
    seed: int = 2026,
) -> dict:
    """从全唐诗、精选宋诗及《唐诗三百首》《千家诗》构建高纯度格律训练集与词表韵律元数据。"""
    bad_chars = set("□囗（）()《》 、？！?!:：;；“”\"'‘’[]【】0123456789abcdefghijklmnopqrstuvwxyz")
    pingshui_path = data_root / "anthologies" / "Pingshui_Rhyme.json"
    raw_tone, even_rhymes = load_raw_pingshui(pingshui_path)

    raw_candidates: List[Tuple[str, str, List[str], int]] = []  # (simp_text, simp_title, clauses, weight)
    seen_texts = set()

    def harvest_items(items: list, weight: int = 1):
        for item in items:
            if not isinstance(item, dict):
                continue
            paras = item.get("paragraphs", [])
            if not isinstance(paras, list) or len(paras) not in (2, 4):
                continue
            lens = {len(line.strip()) for line in paras if isinstance(line, str)}
            if len(lens) != 1 or next(iter(lens)) not in (12, 16):
                continue
            text = "\n".join(line.strip() for line in paras)
            if any(b in text for b in bad_chars):
                continue
            simp = zhconv.convert(text, "zh-cn")
            if any(b in simp for b in bad_chars):
                continue
            clauses = split_poem_clauses(simp)
            if clauses is None:
                continue
            title = zhconv.convert(str(item.get("title", "")), "zh-cn")
            if simp in seen_texts:
                continue
            seen_texts.add(simp)
            raw_candidates.append((simp, title, clauses, weight))

    # 1. 优先收录《唐诗三百首》与《千家诗》名篇（高采样权重 = 3，强化名篇起承转合）
    for anth_name in ("tangshisanbaishou.json", "qianjiashi.json"):
        ap = data_root / "anthologies" / anth_name
        if ap.exists():
            try:
                obj = json.loads(ap.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and "content" in obj:
                    for group in obj["content"]:
                        harvest_items(group.get("content", []), weight=3)
                elif isinstance(obj, list):
                    harvest_items(obj, weight=3)
            except Exception:
                pass

    # 2. 扫描全唐诗 56+ 个分片
    tang_dir = data_root / "tang_shards"
    if tang_dir.exists():
        for p in sorted(tang_dir.glob("poet.tang.*.json")):
            try:
                harvest_items(json.loads(p.read_text(encoding="utf-8")), weight=1)
            except Exception:
                continue

    # 3. 扫描宋诗分片（仅补充高纯度近体诗）
    song_dir = data_root / "song_shards"
    if song_dir.exists():
        for p in sorted(song_dir.glob("poet.song.*.json")):
            try:
                harvest_items(json.loads(p.read_text(encoding="utf-8")), weight=1)
            except Exception:
                continue

    # 4. 用全部候选诗做唐诗刚性位平仄实证消歧
    strict_tone, primary_rhyme = calibrate_empirical_tones(
        [c[2] for c in raw_candidates], raw_tone, even_rhymes
    )

    # 5. 格律提纯：仅保留严守平水韵且平仄契合度 >= 0.88 的正宗近体诗，并对万金油套话扎堆诗降权
    regulated_poems: List[dict] = []
    for simp, title, clauses, weight in raw_candidates:
        score, pat_id = check_poem_prosody_score(clauses, strict_tone, even_rhymes)
        if score < 0.88:
            continue
        cliche_hits = sum(1 for bg in CLICHE_BIGRAMS if bg in simp)
        if cliche_hits >= 4 and weight == 1:
            continue  # 剔除万金油高频词严重堆砌的平庸诗
        n_lines, L = len(clauses), len(clauses[0])
        form_tok = FORM_TO_TOKEN[(n_lines, L)]
        theme_tok = classify_theme(simp, title)
        regulated_poems.append(
            {
                "text": simp,
                "title": title,
                "form": form_tok,
                "theme": theme_tok,
                "weight": weight,
                "score": score,
                "pat_id": pat_id,
            }
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(regulated_poems))
    regulated_poems = [regulated_poems[i] for i in order]

    # 6. 构建 3,055 词表（17 个特殊控制 Token + 标点 + 高频雅字）
    char_counter: Counter = Counter()
    for item in regulated_poems:
        char_counter.update(item["text"])

    # 确保三大标点紧随控制 Token 之后 (17: '，', 18: '。', 19: '\n')
    fixed_punct = ["，", "。", "\n"]
    for pc in fixed_punct:
        char_counter.pop(pc, None)

    n_char_slots = vocab_size - len(SPECIAL_TOKENS) - len(fixed_punct)
    top_chars = [c for c, _ in char_counter.most_common(n_char_slots)]
    itos = list(SPECIAL_TOKENS) + fixed_punct + top_chars
    while len(itos) < vocab_size:
        itos.append(f"<EXTRA_{len(itos)}>")
    stoi = {c: i for i, c in enumerate(itos)}

    # 再次剔除含有 <UNK> 极生僻字的少量长尾诗，让模型 100% 不学残缺字面
    clean_poems = []
    for item in regulated_poems:
        if all(ch in stoi for ch in item["text"]):
            clean_poems.append(item)

    # 7. 为词表每个 Token 打包紧凑韵律表（前端仅需几个数组，几 KB）
    # ps_mask[V]: bit0=平, bit1=仄, bit2..7=主平水韵(0..30), bit8..10=粗词性(0..5)
    # xy_mask[V]: bit0=新韵平, bit1=新韵仄, bit2..6=新韵部(0..14)
    ps_mask = [0] * vocab_size
    xy_mask = [0] * vocab_size
    # 多韵字扩展映射：若某字跨两个平水韵部，额外记录便于首句入韵识别
    ps_multi_rhymes: Dict[int, List[int]] = {}

    for tid, tok in enumerate(itos):
        if tid < 20 or tok.startswith("<"):
            continue
        st = strict_tone.get(tok, 0)
        xt, xr = get_xinyun_info(tok)
        if st == 0:
            st = xt
        pr = primary_rhyme.get(tok, 0) if (st & 1) else 0
        pos = get_coarse_pos(tok)
        ps_mask[tid] = (st & 3) | ((pr & 0x3F) << 2) | ((pos & 0x7) << 8)
        xy_mask[tid] = (xt & 3) | ((xr & 0x1F) << 2)
        ers = even_rhymes.get(tok, [])
        if len(ers) > 1 and (st & 1):
            ps_multi_rhymes[tid] = ers

    # 8. 计算全语料诗内字共现 PMI + 8 维 SVD 意象嵌入（Int8 [V, 8]，用于毫秒级 Best-of-8 意象连贯度打分）
    cooc = np.zeros((vocab_size, vocab_size), dtype=np.float32)
    unigram = np.ones(vocab_size, dtype=np.float32)
    for item in clean_poems:
        # 提取一首诗内的去重实词字集合
        tids = list({stoi[ch] for ch in item["text"] if stoi[ch] >= 20})
        for t in tids:
            unigram[t] += 1.0
        for i in range(len(tids)):
            ti = tids[i]
            for j in range(i + 1, len(tids)):
                tj = tids[j]
                cooc[ti, tj] += 1.0
                cooc[tj, ti] += 1.0

    total_docs = max(float(len(clean_poems)), 1.0)
    # 正点互信息 PPMI
    prob_i = unigram / total_docs
    denom = np.outer(prob_i, prob_i) * total_docs + 1e-6
    ppmi = np.maximum(np.log((cooc + 1e-6) / denom), 0.0)
    # 用前 8 个奇异向量提取紧凑意象空间
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    emb8 = u[:, :8] * np.sqrt(s[:8])
    norms = np.linalg.norm(emb8, axis=1, keepdims=True) + 1e-6
    emb8_norm = emb8 / norms
    emb8_int8 = np.clip(np.round(emb8_norm * 127.0), -127, 127).astype(np.int8)
    emb8_int8[:20] = 0

    return {
        "poems": clean_poems,
        "itos": itos,
        "stoi": stoi,
        "ps_mask": ps_mask,
        "xy_mask": xy_mask,
        "ps_multi_rhymes": ps_multi_rhymes,
        "emb8_int8": emb8_int8,
    }


def build_oov_proxy_table(itos: List[str], ps_mask: Sequence[int], pingshui_path: Path) -> Tuple[str, List[int]]:
    """为不在 3,055 古诗词表中的现代常用汉字（如“婷、萱、涵、梓、琪”等）构建同音同平仄同韵部的词表内代理字映射。

    这样用户输入任意现代人名或字词时：
    1. 画面展示与导出 100% 保留用户原字（绝不吞字或变字）；
    2. 模型内部推理与格律押韵自动借用同音同韵古字（如“婷”借“亭”入下平九青韵）。
    """
    stoi = {c: i for i, c in enumerate(itos)}
    raw_tone, even_rhymes = load_raw_pingshui(pingshui_path)

    # 为词表内汉字建立索引：(完整带调拼音, 平水韵部) -> tid, (带调拼音) -> tid, (韵母, 平仄) -> tid
    by_py_rhyme: Dict[Tuple[str, int], int] = {}
    by_py_tone: Dict[str, int] = {}
    by_final_tone: Dict[Tuple[str, int], int] = {}
    by_tone_only: Dict[int, int] = {1: stoi.get("平", 25), 2: stoi.get("月", 26)}

    # 按词表顺序（即词频从高到低）建立首个最佳常用古字代理
    for tid in range(20, len(itos)):
        tok = itos[tid]
        if tok.startswith("<"):
            continue
        m = ps_mask[tid]
        t_bits = m & 3
        r_id = (m >> 2) & 0x3F
        py_list = pinyin(tok, style=Style.TONE3, heteronym=False)
        fin_list = pinyin(tok, style=Style.FINALS, heteronym=False)
        py_str = py_list[0][0] if py_list and py_list[0] else ""
        fin_str = fin_list[0][0] if fin_list and fin_list[0] else ""
        if py_str:
            if r_id > 0 and (py_str, r_id) not in by_py_rhyme:
                by_py_rhyme[(py_str, r_id)] = tid
            if py_str not in by_py_tone:
                by_py_tone[py_str] = tid
        if fin_str:
            for tb in (1, 2):
                if (t_bits & tb) and (fin_str, tb) not in by_final_tone:
                    by_final_tone[(fin_str, tb)] = tid

    oov_chars: List[str] = []
    oov_proxies: List[int] = []

    # 覆盖全部常见中日韩统一表意文字中具有常用拼音或平水韵记录的现代字
    candidate_pool = set(raw_tone.keys())
    # 补充 Unicode 常用汉字区间 (0x4E00..0x9FA5) 中常见现代字
    for cp in range(0x4E00, 0x9FA6):
        candidate_pool.add(chr(cp))

    for ch in sorted(candidate_pool):
        if ch in stoi or len(ch) != 1:
            continue
        py_list = pinyin(ch, style=Style.TONE3, heteronym=False)
        if not py_list or not py_list[0] or py_list[0][0] == ch:
            continue
        py_str = py_list[0][0]
        fin_list = pinyin(ch, style=Style.FINALS, heteronym=False)
        fin_str = fin_list[0][0] if fin_list and fin_list[0] else ""

        tone_digit = py_str[-1] if py_str[-1].isdigit() else "1"
        is_even = tone_digit in ("1", "2")
        if ch in raw_tone and raw_tone[ch] in (1, 2):
            is_even = raw_tone[ch] == 1
        t_key = 1 if is_even else 2
        ers = even_rhymes.get(ch, [])
        r_id = ers[0] if (is_even and ers) else 0

        proxy = None
        if r_id > 0 and (py_str, r_id) in by_py_rhyme:
            proxy = by_py_rhyme[(py_str, r_id)]
        elif py_str in by_py_tone:
            cand_tid = by_py_tone[py_str]
            # 确保平仄不冲突（例如避免入声字误代理现代平声字）
            if ps_mask[cand_tid] & t_key:
                proxy = cand_tid
        if proxy is None and fin_str and (fin_str, t_key) in by_final_tone:
            proxy = by_final_tone[(fin_str, t_key)]
        if proxy is None:
            proxy = by_tone_only[t_key]

        oov_chars.append(ch)
        oov_proxies.append(int(proxy))

    return "".join(oov_chars), oov_proxies


class ProsodyEngine:
    """运行期双韵书格律约束状态机（FSM）+ 对仗引导 + Best-of-N 意象重排器。"""

    def __init__(
        self,
        itos: List[str],
        ps_mask: Sequence[int],
        xy_mask: Sequence[int],
        emb8_int8: np.ndarray,
    ):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}
        self.V = len(itos)
        self.ps_mask = np.asarray(ps_mask, dtype=np.int32)
        self.xy_mask = np.asarray(xy_mask, dtype=np.int32)
        self.emb8 = np.asarray(emb8_int8, dtype=np.float32) / 127.0

        self.comma_id = self.stoi["，"]
        self.period_id = self.stoi["。"]
        self.nl_id = self.stoi["\n"]
        self.eos_id = 2

        # 预构建快速布尔掩码表
        self._cache_tables("pingshui")
        self._cache_tables("xinyun")

    def _cache_tables(self, scheme: str):
        arr = self.ps_mask if scheme == "pingshui" else self.xy_mask
        n_rhymes = 30 if scheme == "pingshui" else 14
        r_mask = 0x3F if scheme == "pingshui" else 0x1F

        is_char = np.zeros(self.V, dtype=bool)
        is_char[20:] = [not self.itos[i].startswith("<") for i in range(20, self.V)]

        even_ok = is_char & ((arr & 1) != 0)
        oblique_ok = is_char & ((arr & 2) != 0)
        rhyme_ids = (arr >> 2) & r_mask
        rhyme_buckets = {}
        for r in range(1, n_rhymes + 1):
            rhyme_buckets[r] = even_ok & (rhyme_ids == r)

        pos_ids = (self.ps_mask >> 8) & 0x7
        pos_buckets = {p: is_char & (pos_ids == p) for p in range(1, 6)}

        setattr(
            self,
            f"_{scheme}",
            {
                "is_char": is_char,
                "even_ok": even_ok,
                "oblique_ok": oblique_ok,
                "rhyme_ids": rhyme_ids,
                "rhyme_buckets": rhyme_buckets,
                "pos_ids": pos_ids,
                "pos_buckets": pos_buckets,
            },
        )

    def make_batch_processor(
        self,
        n_lines: int,
        line_len: int,
        prefix_len: int,
        scheme: str = "pingshui",
        target_rhyme: int = 0,
        antithesis_boost: float = 1.6,
    ):
        """创建逐 step 严格控制标点位置、平仄定式、孤平/三平调/三仄尾、押韵及对仗的批量处理器。"""
        tb = getattr(self, f"_{scheme}")
        patterns = get_form_patterns(n_lines, line_len)  # 4 套定式
        # 构建整首诗正文每个偏移位置的 (line_idx, char_idx_in_line or punct_type)
        slot_plan: List[Tuple[str, int, int]] = []
        for li in range(n_lines):
            for ci in range(line_len):
                slot_plan.append(("char", li, ci))
            if li % 2 == 0:
                slot_plan.append(("comma", li, -1))
            else:
                slot_plan.append(("period", li, -1))
                if li < n_lines - 1:
                    slot_plan.append(("nl", li, -1))
        slot_plan.append(("eos", n_lines, -1))

        def processor(step: int, idx: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            B, cur_len = idx.shape
            device = logits.device
            body_pos = cur_len - prefix_len  # 当前即将生成的正文下标 (0..len(slot_plan)-1)
            if body_pos < 0 or body_pos >= len(slot_plan):
                logits[:, :] = float("-inf")
                logits[:, self.eos_id] = 0.0
                return logits

            kind, li, ci = slot_plan[body_pos]
            if kind != "char":
                target_tok = {
                    "comma": self.comma_id,
                    "period": self.period_id,
                    "nl": self.nl_id,
                    "eos": self.eos_id,
                }[kind]
                logits[:, :] = float("-inf")
                logits[:, target_tok] = 0.0
                return logits

            # 当前需要生成第 li 句第 ci 个汉字：对 batch 中每一条样本独立解析其已锁定的定式与韵部
            for b in range(B):
                seq = idx[b, prefix_len:].tolist()
                # 解析已生成的各句汉字 ID
                lines_so_far: List[List[int]] = [[] for _ in range(n_lines)]
                for pos_i, tid in enumerate(seq):
                    k_i, l_i, c_i = slot_plan[pos_i]
                    if k_i == "char":
                        lines_so_far[l_i].append(tid)

                # 筛选与已生成汉字兼容的定式 (0..3)
                valid_pats = []
                for pid, pat_lines in enumerate(patterns):
                    compat = True
                    for l_chk in range(li + 1):
                        gen_chars = lines_so_far[l_chk]
                        for c_chk, tid_chk in enumerate(gen_chars):
                            rule = pat_lines[l_chk][c_chk]
                            if rule in ("P", "R") and not tb["even_ok"][tid_chk]:
                                compat = False
                                break
                            if rule == "Z" and not tb["oblique_ok"][tid_chk]:
                                compat = False
                                break
                            if rule == "R" and tb["rhyme_ids"][tid_chk] == 0:
                                compat = False
                                break
                        if not compat:
                            break
                    if compat:
                        valid_pats.append(pid)
                if not valid_pats:
                    valid_pats = [0, 1, 2, 3]

                # 检查是否已确定韵部 (target_rhyme 或已生成的 'R' 位字)
                locked_rhyme = target_rhyme
                used_rhyme_tids = set()
                if locked_rhyme == 0:
                    # 取第一个所有 valid_pats 都认为是韵脚，或首句已入韵的韵部
                    for l_chk in range(li + 1):
                        if len(lines_so_far[l_chk]) == line_len:
                            end_tid = lines_so_far[l_chk][-1]
                            if l_chk % 2 == 1:
                                used_rhyme_tids.add(end_tid)
                                r_val = int(tb["rhyme_ids"][end_tid])
                                if r_val > 0 and locked_rhyme == 0:
                                    locked_rhyme = r_val
                            elif l_chk == 0:
                                # 若所有有效定式在首句均要求 'R'，则首句末字即定韵！
                                if all(patterns[p][0][-1] == "R" for p in valid_pats):
                                    r_val = int(tb["rhyme_ids"][end_tid])
                                    if r_val > 0:
                                        locked_rhyme = r_val
                                        used_rhyme_tids.add(end_tid)
                else:
                    for l_chk in range(li):
                        if len(lines_so_far[l_chk]) == line_len and (l_chk % 2 == 1 or patterns[valid_pats[0]][l_chk][-1] == "R"):
                            used_rhyme_tids.add(lines_so_far[l_chk][-1])

                # 汇总当前位置 (li, ci) 在所有有效定式下允许的汉字集合（并集）
                allow_mask = np.zeros(self.V, dtype=bool)
                for pid in valid_pats:
                    rule = patterns[pid][li][ci]
                    if rule == "R":
                        if locked_rhyme > 0:
                            m = tb["rhyme_buckets"][locked_rhyme].copy()
                        else:
                            m = tb["even_ok"] & (tb["rhyme_ids"] > 0)
                        for ut in used_rhyme_tids:
                            m[ut] = False  # 严禁重韵
                    elif rule == "P":
                        m = tb["even_ok"]
                    elif rule == "Z":
                        m = tb["oblique_ok"].copy()
                        # 非韵句末字严禁撞入同一平声韵部（防挤韵/撞韵）
                        if ci == line_len - 1 and locked_rhyme > 0:
                            m &= tb["rhyme_ids"] != locked_rhyme
                    else:
                        m = tb["is_char"]
                    allow_mask |= m

                # 防近距离同字复读（除首句叠字修辞外，屏蔽本首已出现的实词汉字）
                used_all = [t for ln in lines_so_far for t in ln]
                for ut in used_all:
                    allow_mask[ut] = False

                if not allow_mask.any():
                    allow_mask = tb["is_char"].copy()

                disallowed_t = torch.from_numpy(~allow_mask).to(device)
                logits[b, disallowed_t] = float("-inf")

                # 律诗颔联(第3->4句: li=3)与颈联(第5->6句: li=5)词性对仗软增益
                if n_lines == 8 and li in (3, 5) and ci < len(lines_so_far[li - 1]):
                    prev_tid = lines_so_far[li - 1][ci]
                    prev_pos = int(tb["pos_ids"][prev_tid])
                    if prev_pos in tb["pos_buckets"]:
                        same_pos_mask = torch.from_numpy(tb["pos_buckets"][prev_pos] & allow_mask).to(device)
                        logits[b, same_pos_mask] += antithesis_boost

            return logits

        return processor, len(slot_plan)

    def score_and_rerank(
        self,
        candidates: List[str],
        log_probs: Optional[List[float]] = None,
        scheme: str = "pingshui",
    ) -> List[dict]:
        """对 Batch 生成的多首满格律候选诗进行句法自然度(LogProb)、四时时空逻辑、意象连贯度与对仗度综合排序。"""
        results = []
        tb = getattr(self, f"_{scheme}")
        rhyme_names = PINGSHUI_EVEN_NAMES if scheme == "pingshui" else XINYUN_NAMES
        seasons = [
            set("春桃杏莺梨杨芳"),
            set("夏荷莲暑蝉"),
            set("秋菊霜砧枫芦"),
            set("冬雪冰腊"),
        ]

        for idx_c, poem in enumerate(candidates):
            clauses = split_poem_clauses(poem)
            if not clauses:
                continue
            n_lines, L = len(clauses), len(clauses[0])
            # 1. 意象聚拢度（全诗实词 8 维 SVD 向量的平均余弦相似度）
            tids = [self.stoi.get(ch, 0) for cl in clauses for ch in cl if self.stoi.get(ch, 0) >= 20]
            content_tids = [t for t in tids if tb["pos_ids"][t] != 5]
            if len(content_tids) >= 4:
                vecs = self.emb8[content_tids]
                sim_mat = vecs @ vecs.T
                n_v = len(content_tids)
                coherence = float((sim_mat.sum() - np.trace(sim_mat)) / max(n_v * (n_v - 1), 1))
            else:
                coherence = 0.0

            # 2. 四时逻辑自洽检查（严防跨句“春雨”接“秋风”的 AI 时空错乱）
            active_seasons = set()
            for cl in clauses:
                if "春秋" in cl or "冬夏" in cl:
                    continue
                for si, sset in enumerate(seasons):
                    if any(ch in sset for ch in cl):
                        active_seasons.add(si)
            logic_penalty = 2.5 if len(active_seasons) >= 2 else 0.0

            # 3. 律诗中联对仗工整度 (0..1)
            antithesis = 1.0
            if n_lines == 8:
                hits, tot = 0, 0
                for l_up, l_dn in ((2, 3), (4, 5)):
                    for c1, c2 in zip(clauses[l_up], clauses[l_dn]):
                        t1, t2 = self.stoi.get(c1, 0), self.stoi.get(c2, 0)
                        tot += 1
                        if tb["pos_ids"][t1] == tb["pos_ids"][t2]:
                            hits += 1
                antithesis = hits / max(tot, 1)

            # 4. 去 AI 万金油拼贴惩罚
            cliche_count = sum(1 for bg in CLICHE_BIGRAMS if bg in poem)
            cliche_penalty = max(0, cliche_count - 1) * 0.25

            # 5. 格律与韵部标注
            rhyme_end_tid = self.stoi.get(clauses[1][-1], 0)
            r_id = int(tb["rhyme_ids"][rhyme_end_tid])
            rhyme_label = rhyme_names[r_id - 1] if 1 <= r_id <= len(rhyme_names) else "通韵"

            # 以模型原生句法流畅度 lp 为第一主干，辅以意象连贯与四时逻辑守卫
            lp = log_probs[idx_c] if log_probs is not None else -3.5
            total_score = lp * 1.15 + coherence * 0.95 + antithesis * 0.65 - cliche_penalty - logic_penalty
            results.append(
                {
                    "poem": poem,
                    "clauses": clauses,
                    "rhyme": rhyme_label,
                    "log_prob": round(lp, 3),
                    "coherence": round(min(99, max(76, int(80 + coherence * 62) - (15 if logic_penalty > 0 else 0))), 1),
                    "antithesis": round(int(antithesis * 100), 1),
                    "cliche_count": cliche_count,
                    "total_score": total_score,
                }
            )

        results.sort(key=lambda x: x["total_score"], reverse=True)
        return results
