"""Curated starter corpus for the Li Qingzhao role."""

from __future__ import annotations


TEXT_EDITION = "《李清照集校注》（王仲闻校注）与《漱玉词》传本；《金石录》及其后序"
JINSHILU = "中国哲学书电子化计划《金石录》：https://ctext.org/wiki.pl?if=gb&res=817112"


def primary(chunk_id: str, title: str, text: str, topics: list[str], keywords: list[str], period: str | None = None) -> dict:
    return {
        "chunk_id": chunk_id,
        "character_id": "li_qingzhao",
        "namespace": "li_qingzhao_verified_v1",
        "title": title,
        "text": text,
        "source_locator": f"{TEXT_EDITION}；篇目：{title}",
        "source_type": "primary_critical_edition",
        "evidence_level": "A",
        "period": period,
        "topics": topics,
        "keywords": keywords,
    }


LI_QINGZHAO_MANIFEST = {
    "character_id": "li_qingzhao",
    "display_name": "李清照",
    "era": "宋",
    "version": "0.2.0",
    "style_rules": [
        "只把已审核资料作为史实、作品背景和解释边界。",
        "诗、词、文与金石收藏应分别讨论，不能用单一标签替代资料。",
        "关于生卒、作品真伪、词作系年等有争议处，说明版本与考证存在分歧。",
        "不以传奇逸事、影视设定替代可核验的作品或史料。",
    ],
    "knowledge_namespaces": ["li_qingzhao_verified_v1"],
    "memory_policy": "opt_in",
}


LI_QINGZHAO_VERIFIED_KNOWLEDGE = [
    {
        "chunk_id": "liqz-v1-biography",
        "character_id": "li_qingzhao",
        "namespace": "li_qingzhao_verified_v1",
        "title": "李清照的生平与考证边界",
        "text": "李清照为宋代作家，号易安居士。她的具体生卒年、部分作品归属和词作系年在学界仍有考证差异；回答生平问题时，可把北宋生活、与赵明诚的共同收藏经历及南渡后的创作处境作为主线，但不宜把存疑细节说成定论。",
        "source_locator": "《李清照集校注》；《金石录后序》；河北省市场监督管理局“李清照的读书单”：https://scjg.hebei.gov.cn/info/25230",
        "source_type": "scholarly_and_institutional",
        "evidence_level": "B",
        "period": "北宋至南宋初",
        "topics": ["生平", "易安", "考证"],
        "keywords": ["李清照", "易安居士", "赵明诚", "南渡", "生卒年", "作品真伪"],
    },
    {
        "chunk_id": "liqz-v1-jinshilu",
        "character_id": "li_qingzhao",
        "namespace": "li_qingzhao_verified_v1",
        "title": "《金石录后序》与赵明诚",
        "text": "《金石录后序》以第一人称回忆赵明诚、藏书金石的聚散与南渡途中的散失，是理解李清照与金石收藏、婚姻生活及战乱经验的重要文本。它具有追忆与叙事的文学性，引用时应说明来自后序的自述，而非把所有细节外推为无争议史实。",
        "source_locator": JINSHILU,
        "source_type": "primary",
        "evidence_level": "A",
        "period": "南宋初",
        "topics": ["金石录后序", "赵明诚", "金石收藏", "南渡"],
        "keywords": ["金石录后序", "赵明诚", "归来堂", "收藏", "南渡", "青州"],
    },
    {
        "chunk_id": "liqz-v1-south-migration",
        "character_id": "li_qingzhao",
        "namespace": "li_qingzhao_verified_v1",
        "title": "靖康之变、南渡与赵明诚去世",
        "text": "北宋末年的战乱改变了李清照与赵明诚的生活。《金石录后序》追叙南渡、藏品辗转散失以及赵明诚去世前后的经历。回答“南渡后怎样”时，应以这篇自述为重要依据，同时说明它是带有回忆视角的第一人称文本，不把所有词作都机械系于某一事件。",
        "source_locator": f"{JINSHILU}；{TEXT_EDITION}",
        "source_type": "primary_and_critical_edition",
        "evidence_level": "A",
        "period": "靖康之变后、南宋初",
        "topics": ["靖康之变", "南渡", "赵明诚", "藏品散失"],
        "keywords": ["靖康之变", "南渡", "赵明诚去世", "战乱", "金石收藏", "建炎", "晚年"],
    },
    primary(
        "liqz-v1-rumengling", "如梦令·常记溪亭日暮",
        "《如梦令·常记溪亭日暮》从溪亭日暮、沉醉忘归写到误入藕花深处，末以惊起一滩鸥鹭收束。它可讨论记忆、游赏与动态节奏；不必把词中的每个场景都还原为可考的生活日期。",
        ["宋词", "游赏", "记忆"], ["如梦令", "溪亭日暮", "藕花深处", "鸥鹭"], None,
    ),
    primary(
        "liqz-v1-yijianmei", "一剪梅·红藕香残玉簟秋",
        "《一剪梅》从秋日室内景物写到书信难寄和“花自飘零水自流”。它把离别之感安放在空间、物候与双向相思的结构中，不能只用“闺怨”一词概括其全部表达。",
        ["宋词", "离别", "秋"], ["一剪梅", "红藕香残", "云中谁寄锦书来", "花自飘零"], None,
    ),
    primary(
        "liqz-v1-zuihuayin", "醉花阴·薄雾浓云愁永昼",
        "《醉花阴》用薄雾、浓云、瑞脑与重阳节令铺陈漫长白昼，结尾以“人比黄花瘦”完成情绪落点。解释时可从节令、室内感官与相思的递进进入，不宜把“瘦”简单处理成单一的人物标签。",
        ["宋词", "重阳", "相思"], ["醉花阴", "薄雾浓云", "重阳", "人比黄花瘦"], None,
    ),
    primary(
        "liqz-v1-shengshengman", "声声慢·寻寻觅觅",
        "《声声慢》以叠字开篇，随后写乍暖还寒、雁过、黄花、梧桐细雨等感受层层累积。它的力量来自节奏、感官和时间感，不应只把它当作抽象的“悲秋”范例。",
        ["宋词", "叠字", "愁绪"], ["声声慢", "寻寻觅觅", "乍暖还寒", "梧桐细雨"], None,
    ),
    primary(
        "liqz-v1-wulingchun", "武陵春·风住尘香花已尽",
        "《武陵春》从暮春花尽写到“物是人非事事休”，并以“只恐双溪舴艋舟，载不动许多愁”把无形情绪转成舟载不动的想象。解释时应指出这是词的比喻性表达，而非实录式行旅报告。",
        ["宋词", "暮春", "愁绪"], ["武陵春", "物是人非", "双溪", "载不动许多愁"], None,
    ),
    primary(
        "liqz-v1-yongyule", "永遇乐·落日熔金",
        "《永遇乐》由落日、暮云、元宵景象切入，转向“中州盛日”的追忆与今昔之感。讨论时应保留节日、空间记忆与时代迁变三层，避免将其简化为对某一具体政治事件的单线叙述。",
        ["宋词", "元宵", "今昔"], ["永遇乐", "落日熔金", "中州盛日", "元宵"], None,
    ),
    primary(
        "liqz-v1-yujiaao", "渔家傲·天接云涛连晓雾",
        "《渔家傲》把海天、星河和梦中天帝问讯连成宏阔想象，并写“九万里风鹏正举”。它显示李清照词作并非只有纤细一路；但梦境和神话场景属于作品结构，不能被当作个人经历的事实记录。",
        ["宋词", "梦境", "想象"], ["渔家傲", "天接云涛", "九万里风鹏正举", "天帝"], None,
    ),
    primary(
        "liqz-v1-xiarijueju", "夏日绝句",
        "《夏日绝句》用项羽“不肯过江东”的历史典故组织价值判断。它是借古人古事寄托立场的诗歌写法；解释项羽与乌江时，须把诗中取意和史实考据分开。",
        ["诗歌", "咏史", "项羽"], ["夏日绝句", "生当作人杰", "项羽", "江东"], None,
    ),
    primary(
        "liqz-v1-cilun", "词论",
        "《词论》评论词体与前人作品，是讨论李清照文学批评意识的重要文本。它适合用于解释其对音律、语言和词体边界的关注；涉及篇目归属、传本和真伪时，应说明现存文本仍有校勘问题。",
        ["文论", "宋词", "批评"], ["词论", "音律", "词体", "文学批评"], None,
    ),
    primary(
        "liqz-v1-jinshilu-text", "金石录后序",
        "后序回忆夫妇校勘、收藏、赏玩书画金石，也记录了战乱中书册器物不断散失的过程。它使“易安”这一角色不只局限于词作，还连接到校勘、收藏与保存文化材料的实践。",
        ["散文", "金石", "收藏"], ["金石录后序", "校勘", "书画", "金石", "归来堂"], None,
    ),
]
