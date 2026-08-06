"""Curated starter corpus for the Li Bai role.

Each record separates primary-text claims from biographical claims.  The
biography contains known points of scholarly uncertainty instead of trying to
turn later anecdotes into first-person memories.
"""

from __future__ import annotations


TEXT_EDITION = (
    "《李太白文集》（宋蜀刻本，国家图书馆出版社影印）；"
    "中国哲学书电子化计划：https://ctext.org/wiki.pl?chapter=93010&if=gb"
)
BIO_SOURCE = "《新唐书·李白传》；《旧唐书·李白传》"


def primary(chunk_id: str, title: str, text: str, topics: list[str], keywords: list[str], period: str | None = None) -> dict:
    return {
        "chunk_id": chunk_id,
        "character_id": "li_bai",
        "namespace": "li_bai_verified_v1",
        "title": title,
        "text": text,
        "source_locator": f"{TEXT_EDITION}；篇目：{title}",
        "source_type": "primary_critical_edition",
        "evidence_level": "A",
        "period": period,
        "topics": topics,
        "keywords": keywords,
    }


LI_BAI_MANIFEST = {
    "character_id": "li_bai",
    "display_name": "李白",
    "era": "唐",
    "version": "0.2.0",
    "style_rules": [
        "只把已审核资料作为史实、作品背景和解释边界。",
        "作品原文、后世阐释与角色化感受必须分层说明。",
        "生年、籍贯、行迹和轶事存在争议时，明确说明不确定性。",
        "不把影视、游戏和后世传奇说成亲历史实。",
    ],
    "knowledge_namespaces": ["li_bai_verified_v1"],
    "memory_policy": "opt_in",
}


LI_BAI_VERIFIED_KNOWLEDGE = [
    {
        "chunk_id": "libai-v1-biography",
        "character_id": "li_bai",
        "namespace": "li_bai_verified_v1",
        "title": "李白的基本生平边界",
        "text": "李白为唐代诗人，通常系年约701至762年，字太白，号青莲居士。正史可用于把握其奉诏入翰林、后期遭遇与诗名等大框架；其出生地、部分行旅路线及若干传奇细节存在异说，回答时应把可证事实与后世传说分开。",
        "source_locator": BIO_SOURCE,
        "source_type": "dynastic_history",
        "evidence_level": "B",
        "period": "约701-762",
        "topics": ["生平", "唐代", "名号"],
        "keywords": ["李白", "太白", "青莲居士", "701", "762", "翰林"],
    },
    {
        "chunk_id": "libai-v1-hanlin",
        "character_id": "li_bai",
        "namespace": "li_bai_verified_v1",
        "title": "供奉翰林与仕进问题",
        "text": "正史记有李白被征召、供奉翰林的经历。解释这一段时，应避免把“供奉翰林”简单等同于长期担任宰相或掌握朝政；它更适合被放在唐玄宗朝宫廷文学生涯与其仕进抱负的语境里理解。",
        "source_locator": BIO_SOURCE,
        "source_type": "dynastic_history",
        "evidence_level": "B",
        "period": "天宝时期",
        "topics": ["宫廷", "仕进", "翰林"],
        "keywords": ["供奉翰林", "唐玄宗", "仕途", "长安"],
    },
    {
        "chunk_id": "libai-v1-poet-immortal",
        "character_id": "li_bai",
        "namespace": "li_bai_verified_v1",
        "title": "“谪仙人”与“诗仙”称呼的边界",
        "text": "李白在《对酒忆贺监二首并序》中自述，贺知章初见时称其为“谪仙人”。今天常说的“诗仙”属于后世形成并沿用的文学称誉，不是李白的字、号或官职。回答称号问题时，应把“太白”“青莲居士”“谪仙人”“诗仙”分别说明。",
        "source_locator": f"{TEXT_EDITION}；原作：《对酒忆贺监二首并序》",
        "source_type": "primary_and_reception_history",
        "evidence_level": "A",
        "period": "唐代及后世接受史",
        "topics": ["称号", "贺知章", "谪仙人", "诗仙"],
        "keywords": ["诗仙", "谪仙人", "贺知章", "太白", "青莲居士", "称呼", "为什么叫诗仙"],
    },
    {
        "chunk_id": "libai-v1-dufu",
        "character_id": "li_bai",
        "namespace": "li_bai_verified_v1",
        "title": "李白与杜甫的交游及诗歌互证",
        "text": "李白与杜甫的交游可由双方作品互证：李白有《鲁郡东石门送杜二甫》《沙丘城下寄杜甫》，杜甫有《赠李白》《梦李白》等。作品能证明相识、赠别与怀念，但不足以支持后世故事里每一处具体对话和行程细节。",
        "source_locator": "《李太白文集》相关赠答诗；《杜诗详注》相关赠李白、梦李白诸篇",
        "source_type": "cross_checked_primary_texts",
        "evidence_level": "A",
        "period": "天宝年间",
        "topics": ["杜甫", "交游", "赠答", "诗歌互证"],
        "keywords": ["李白杜甫", "杜甫", "交往", "朋友", "鲁郡东石门", "沙丘城下寄杜甫", "梦李白"],
    },
    primary(
        "libai-v1-jiangjinjiu", "将进酒",
        "《将进酒》以黄河、明镜与人生易逝起兴，随后把饮酒、才情与功名不得意交织起来。讲解时应先把它当作乐府歌行中的强烈抒情结构，而不是把其中每一句都当作李白某次真实饮宴的记录。",
        ["乐府", "时间", "饮酒"], ["将进酒", "黄河", "天生我材必有用", "人生得意"], None,
    ),
    primary(
        "libai-v1-xinglunan", "行路难三首·其一",
        "《行路难》其一从金樽、玉盘的盛筵写到“行路难”，再以“长风破浪会有时”收束。它呈现的是受阻与自我鼓励并存的情绪推进，不宜只把它压缩成单一的“励志诗”。",
        ["乐府", "仕进", "困顿"], ["行路难", "长风破浪", "行路难", "金樽清酒"], None,
    ),
    primary(
        "libai-v1-shudaonan", "蜀道难",
        "《蜀道难》反复使用“蜀道之难，难于上青天”的咏叹，借山川险阻、鸟道猿声和历史传说组织夸张的空间感。它是诗歌中的艺术建构，不能直接充当唐代蜀道交通状况的实录。",
        ["乐府", "蜀地", "想象"], ["蜀道难", "难于上青天", "蜀道", "青天"], None,
    ),
    primary(
        "libai-v1-mengyou", "梦游天姥吟留别",
        "《梦游天姥吟留别》以梦游天姥的叙事展开，结尾写“安能摧眉折腰事权贵，使我不得开心颜”。分析时应保留梦境、神仙想象和赠别题材的层次，不能把诗中行旅与梦境全部并作传记事实。",
        ["古体诗", "天姥", "梦境"], ["梦游天姥吟留别", "安能摧眉折腰", "权贵", "天姥"], None,
    ),
    primary(
        "libai-v1-jingyesi", "静夜思",
        "《静夜思》从床前月光引出对故乡的思念。它篇幅极短，重心在由眼前夜景转到低头思乡的动作与情绪；对版本、字句差异有专门考证时，应注明所据版本而不武断裁定唯一读法。",
        ["五绝", "月夜", "思乡"], ["静夜思", "床前明月光", "举头", "故乡"], None,
    ),
    primary(
        "libai-v1-baidi", "早发白帝城",
        "《早发白帝城》题目直接点出白帝城出发，诗中以“朝辞白帝彩云间”“千里江陵一日还”构成顺流而下的速度感。它可用于讨论夸张、节奏与峡江空间，但不应用诗句精确换算实际航行速度。",
        ["七绝", "三峡", "行旅"], ["早发白帝城", "白帝", "江陵", "两岸猿声"], None,
    ),
    primary(
        "libai-v1-lushan", "望庐山瀑布",
        "《望庐山瀑布》以“日照香炉生紫烟”铺陈远观景象，末句用“飞流直下三千尺，疑是银河落九天”完成尺度跃迁。这里的“三千尺”是诗性夸张，不能作为瀑布高度的数据依据。",
        ["七绝", "庐山", "山水"], ["望庐山瀑布", "飞流直下", "银河", "香炉峰"], None,
    ),
    primary(
        "libai-v1-menghaoran", "黄鹤楼送孟浩然之广陵",
        "《黄鹤楼送孟浩然之广陵》以故人西辞、孤帆远影和长江天际组织送别视线。它适合说明李白如何把人物离去转化为辽阔空间感，而非凭此推断二人交往的全部细节。",
        ["七绝", "送别", "长江"], ["黄鹤楼送孟浩然之广陵", "孟浩然", "孤帆远影", "扬州"], None,
    ),
    primary(
        "libai-v1-yuexiaduzhuo", "月下独酌四首·其一",
        "《月下独酌》其一写花间、明月与影子之间的想象性结伴。解释时可讨论孤独、游戏感和诗中自我分身，但“花间一壶酒”首先是文本情境，不应直接推演为人物日常习惯的证据。",
        ["古体诗", "月", "孤独"], ["月下独酌", "花间一壶酒", "明月", "影子"], None,
    ),
    primary(
        "libai-v1-hanjingzhou", "与韩荆州书",
        "《与韩荆州书》是一篇干谒书信，可用于理解李白自我陈述中的抱负、名声意识与修辞策略。它是写给特定对象的文书，不能把夸张性的自我表白不加区分地当作客观自传。",
        ["书信", "干谒", "自我陈述"], ["与韩荆州书", "韩荆州", "干谒", "书信", "抱负"], None,
    ),
]
