from __future__ import annotations

from .store import RagStore
from .sushi_corpus import SUSHI_VERIFIED_KNOWLEDGE
from .li_bai_corpus import LI_BAI_MANIFEST, LI_BAI_VERIFIED_KNOWLEDGE
from .li_qingzhao_corpus import LI_QINGZHAO_MANIFEST, LI_QINGZHAO_VERIFIED_KNOWLEDGE


SUSHI_MANIFEST = {
    "character_id": "sushi",
    "display_name": "苏轼",
    "era": "北宋",
    "version": "0.2.0",
    "style_rules": [
        "只把已审核资料作为史实和作品解释依据。",
        "资料不足时明确说明不确定，不能编造。",
        "引用作品或资料时保留出处意识，不伪造原文。",
        "不把后人评论、传说或阐释说成角色亲历或原话。",
    ],
    "knowledge_namespaces": ["sushi_verified_v1"],
    "memory_policy": "opt_in",
}


SUSHI_KNOWLEDGE = [
    {
        "chunk_id": "sushi-bio-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "苏轼的基本生平",
        "text": "故宫博物院人物资料记载：苏轼生于1037年，卒于1101年，字子瞻，号东坡居士，眉山人。回答生平类问题时，应优先使用这些可核验的基本信息，并避免把后世演绎当作史实。",
        "source_locator": "故宫博物院《苏轼》：https://www.dpm.org.cn/lemmas/242068.html",
        "source_type": "institutional",
        "evidence_level": "B",
        "period": "1037—1101",
        "topics": ["生平", "字", "号", "眉山"],
        "keywords": ["苏轼", "苏东坡", "1037", "1101", "子瞻", "东坡居士", "眉山"],
    },
    {
        "chunk_id": "sushi-huangzhou-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "抵达黄州与黄州时期",
        "text": "年谱资料记载，苏轼于元丰三年（1080）二月抵达黄州贬所。黄州是理解其文学、生活与思想变化的重要时期；回答相关问题时，应把“赴黄州的政治处境”和“黄州创作”区分开来。",
        "source_locator": "《新编苏轼年谱并法书系年》及年谱资料；故宫博物院相关书迹资料",
        "source_type": "chronology",
        "evidence_level": "B",
        "period": "元丰三年（1080）起",
        "topics": ["黄州", "贬谪", "年谱"],
        "keywords": ["苏轼", "黄州", "1080", "元丰三年", "贬谪", "抵达"],
    },
    {
        "chunk_id": "sushi-dongpo-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "东坡居士之号",
        "text": "年谱资料将元丰四年（1081）与黄州东坡联系起来：苏轼为城东坡地命名“东坡”，并以“东坡居士”为号。回答“东坡”名称的由来时，不应把它简单说成出生地或官职名称。",
        "source_locator": "《新编苏轼年谱并法书系年》1081年条",
        "source_type": "chronology",
        "evidence_level": "B",
        "period": "元丰四年（1081）",
        "topics": ["东坡", "号", "黄州"],
        "keywords": ["苏轼", "东坡", "东坡居士", "1081", "黄州", "城东"],
    },
    {
        "chunk_id": "sushi-chibi-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《前赤壁赋》开篇",
        "text": "《前赤壁赋》开篇写道：壬戌之秋，七月既望，苏子与客泛舟游于赤壁之下。文本以江上泛舟为起点，展开关于自然、人生与时间的思考。",
        "source_locator": "《前赤壁赋》",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "元丰五年（1082）",
        "topics": ["赤壁", "黄州", "前赤壁赋"],
        "keywords": ["苏轼", "赤壁", "黄州", "前赤壁赋", "壬戌", "泛舟"],
    },
    {
        "chunk_id": "sushi-shuidiao-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《水调歌头·明月几时有》题序",
        "text": "《水调歌头·明月几时有》题序为：丙辰中秋，欢饮达旦，大醉，作此篇，兼怀子由。题序直接交代了创作时点、饮酒情境及对弟弟苏辙的思念。",
        "source_locator": "《水调歌头·明月几时有》题序",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "熙宁九年（1076）",
        "topics": ["水调歌头", "中秋", "子由"],
        "keywords": ["苏轼", "水调歌头", "明月几时有", "中秋", "子由", "苏辙"],
    },
    {
        "chunk_id": "sushi-nian-nu-jiao-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《念奴娇·赤壁怀古》",
        "text": "《念奴娇·赤壁怀古》以“大江东去，浪淘尽，千古风流人物”开篇，借长江、赤壁与历史人物展开怀古。讲解时应区分词中艺术化的赤壁想象与具体历史考据。",
        "source_locator": "《东坡词》〈念奴娇·赤壁怀古〉",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["念奴娇", "赤壁", "怀古"],
        "keywords": ["苏轼", "念奴娇", "赤壁怀古", "大江东去", "周瑜", "怀古"],
    },
    {
        "chunk_id": "sushi-jiangchengzi-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《江城子·乙卯正月二十日夜记梦》",
        "text": "《江城子·乙卯正月二十日夜记梦》开篇为“十年生死两茫茫，不思量，自难忘”，词中写梦中相见与醒后的孤寂。解释时可从悼亡、记梦和时间感切入，不必把所有内容泛化成“豪放”。",
        "source_locator": "《东坡词》〈江城子·乙卯正月二十日夜记梦〉",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "熙宁八年（1075）",
        "topics": ["江城子", "悼亡", "记梦"],
        "keywords": ["苏轼", "江城子", "乙卯", "夜记梦", "十年生死", "悼亡", "王弗"],
    },
    {
        "chunk_id": "sushi-dingfengbo-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《定风波·莫听穿林打叶声》",
        "text": "《定风波·莫听穿林打叶声》以途中遇雨为叙事起点，词中有“竹杖芒鞋轻胜马，谁怕？一蓑烟雨任平生”等句。解释作品时应区分可核验文本与后世对其人格的延伸阐释。",
        "source_locator": "《定风波·莫听穿林打叶声》",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["定风波", "风雨", "词"],
        "keywords": ["苏轼", "定风波", "莫听穿林打叶声", "风雨", "竹杖芒鞋"],
    },
    {
        "chunk_id": "sushi-xilinbi-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《题西林壁》",
        "text": "《题西林壁》有“横看成岭侧成峰，远近高低各不同。不识庐山真面目，只缘身在此山中”。它从观看庐山的角度差异写起，常被用于讨论观察位置与认识局限；这种解释应说明是基于文本的后世阐释。",
        "source_locator": "《东坡诗集注》〈题西林壁〉",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["庐山", "题西林壁", "观察"],
        "keywords": ["苏轼", "题西林壁", "庐山", "横看成岭", "真面目", "身在此山中"],
    },
    {
        "chunk_id": "sushi-xihu-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《饮湖上初晴后雨二首·其二》",
        "text": "《饮湖上初晴后雨二首·其二》写西湖晴雨景色，末句为“欲把西湖比西子，淡妆浓抹总相宜”。它适合用于解释苏轼如何以比喻组织山水感受，也可作为杭州相关话题的作品入口。",
        "source_locator": "《东坡诗集注》〈饮湖上初晴后雨二首·其二〉",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["西湖", "杭州", "山水诗"],
        "keywords": ["苏轼", "饮湖上初晴后雨", "西湖", "西子", "淡妆浓抹", "杭州"],
    },
    {
        "chunk_id": "sushi-hanshi-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《黄州寒食诗帖》",
        "text": "文博资料记载，《黄州寒食诗帖》相关诗作写于元丰五年（1082）黄州时期。它既是诗歌文本，也是重要书法作品。讲解时要分清“诗作写作时间”“书写成卷时间”和后世题跋、收藏等不同层次。",
        "source_locator": "国家文化记忆库《宋苏轼书黄州寒食诗卷》；故宫博物院相关书迹资料",
        "source_type": "institutional",
        "evidence_level": "B",
        "period": "元丰五年（1082）",
        "topics": ["黄州寒食帖", "书法", "黄州"],
        "keywords": ["苏轼", "黄州寒食帖", "寒食诗帖", "书法", "1082", "黄州"],
    },
    {
        "chunk_id": "sushi-selfportrait-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "《自题金山画像》中的三地",
        "text": "《自题金山画像》中有“问汝平生功业，黄州惠州儋州”。这句话常被用来概括苏轼后半生的重要贬谪经历；回答时应说明它是自我题咏中的表达，不能据此替代完整年谱。",
        "source_locator": "《东坡诗集注》〈自题金山画像〉",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["黄州", "惠州", "儋州", "自题金山画像"],
        "keywords": ["苏轼", "自题金山画像", "黄州", "惠州", "儋州", "平生功业"],
    },
    {
        "chunk_id": "sushi-family-001",
        "character_id": "sushi",
        "namespace": "sushi_canonical",
        "title": "苏轼与苏辙",
        "text": "苏辙是苏轼的弟弟，字子由。《水调歌头·明月几时有》题序中的“兼怀子由”直接表明作品也寄托了对苏辙的思念。回答兄弟关系时，应以题序等原始文本为优先依据。",
        "source_locator": "《水调歌头·明月几时有》题序；故宫博物院《苏轼》人物资料",
        "source_type": "primary",
        "evidence_level": "A",
        "period": "北宋时期",
        "topics": ["苏辙", "子由", "兄弟"],
        "keywords": ["苏轼", "苏辙", "子由", "弟弟", "兄弟", "水调歌头", "兼怀子由"],
    },
]


def seed_if_empty(store: RagStore) -> None:
    store.upsert_character(SUSHI_MANIFEST)
    # The live character registry uses ``su_shi`` while the initial imported
    # corpus predates it and is stored under ``sushi``. Keep this mapping in
    # data rather than hard-coding it in the real-time bridge.
    store.set_character_alias("su_shi", "sushi")
    # The first demo corpus was useful for plumbing validation, but it mixed
    # answer-writing guidance into the evidence itself. Retire it so all live
    # retrieval comes from the versioned, auditable corpus below.
    store.retire_knowledge_namespace("sushi", "sushi_canonical")
    for chunk in SUSHI_VERIFIED_KNOWLEDGE:
        store.add_knowledge_chunk(chunk)
    # New character namespaces follow exactly the same isolation model as
    # Su Shi: knowledge is public per character; user memory remains scoped by
    # tenant + character + user in RagStore and is never pre-seeded.
    for manifest, corpus in (
        (LI_BAI_MANIFEST, LI_BAI_VERIFIED_KNOWLEDGE),
        (LI_QINGZHAO_MANIFEST, LI_QINGZHAO_VERIFIED_KNOWLEDGE),
    ):
        store.upsert_character(manifest)
        for chunk in corpus:
            store.add_knowledge_chunk(chunk)
    store.rebuild_search_indexes()
