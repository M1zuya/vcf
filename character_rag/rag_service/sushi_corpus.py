"""Curated, auditable starter corpus for the Su Shi character.

The entries intentionally contain short factual units and original
interpretation boundaries rather than copied study-guide prose.  Primary-text
items are anchored to a documented modern edition; institution items retain
their original public URL for later audit and replacement.
"""

TEXT_EDITION = (
    "《苏轼》（中华传统文化百部经典，国家图书馆出版社，2022）。"
    "该书以《苏文忠公全集》、王文诰《苏文忠公诗编注集成》、元延祐本《东坡乐府》为底本。"
)
DPM_BIO = "故宫博物院《苏轼》词条：https://www.dpm.org.cn/lemmas/242068.html"
DPM_EXHIBITION = (
    "故宫博物院“千古风流人物——故宫博物院藏苏轼主题书画特展”"
    "（北京市文物局转载）：https://wwj.beijing.gov.cn/bjww/362679/483700/10871819/index.html"
)
CHRONOLOGY = "《苏轼年谱长编》相关黄州条；与作品原文交叉核对"


def primary(
    chunk_id: str, title: str, text: str, topics: list[str], keywords: list[str], period: str | None = None
) -> dict:
    return {
        "chunk_id": chunk_id,
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": title,
        "text": text,
        "source_locator": f"{TEXT_EDITION} 原作：{title}",
        "source_type": "primary_critical_edition",
        "evidence_level": "A",
        "period": period,
        "topics": topics,
        "keywords": keywords,
    }


SUSHI_VERIFIED_KNOWLEDGE = [
    {
        "chunk_id": "sushi-v2-biography",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "苏轼的基本身份与仕宦经历",
        "text": "苏轼生于1037年，卒于1101年，字子瞻，号东坡居士，眉山人。嘉祐二年进士；曾知密州、徐州、湖州，后经历黄州、惠州、儋州等贬谪与北归。回答生平问题时，应区分任职、贬谪、作品与后世评价。",
        "source_locator": DPM_BIO,
        "source_type": "institutional_biography",
        "evidence_level": "B",
        "period": "1037-1101",
        "topics": ["生平", "仕宦", "贬谪"],
        "keywords": ["苏轼", "子瞻", "东坡居士", "眉山", "黄州", "惠州", "儋州"],
    },
    {
        "chunk_id": "sushi-v2-wutai-huangzhou",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "乌台诗案与贬谪黄州",
        "text": "元丰二年（1079），苏轼因诗文获罪，史称“乌台诗案”。结案后被责授黄州团练副使、本州安置且不得签书公事，元丰三年（1080）抵达黄州。黄州因此成为理解其东坡之号及这一时期诗、词、赋、书法创作的重要时间背景；案件经过与作品解释仍应分层说明。",
        "source_locator": "《宋史·苏轼传》；《苏轼年谱长编》元丰二年至三年条；故宫博物院苏轼相关研究资料",
        "source_type": "dynastic_history_and_scholarly_chronology",
        "evidence_level": "B",
        "period": "元丰二年至三年（1079-1080）",
        "topics": ["乌台诗案", "黄州", "贬谪", "年谱"],
        "keywords": ["乌台诗案", "御史台", "黄州团练副使", "本州安置", "不得签书公事", "1080"],
    },
    {
        "chunk_id": "sushi-v2-dongpo-name",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "“东坡居士”之号",
        "text": "“东坡居士”与苏轼黄州时期营治城东坡地的经历相关。它是号别，不是籍贯、官职或作品名；解释时应把它放回黄州生活的脉络中。",
        "source_locator": CHRONOLOGY,
        "source_type": "scholarly_chronology",
        "evidence_level": "B",
        "period": "元丰四年后",
        "topics": ["东坡", "黄州", "名号"],
        "keywords": ["东坡居士", "东坡", "黄州", "号", "由来"],
    },
    {
        "chunk_id": "sushi-v2-family",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "苏轼与苏辙：兄弟与“子由”",
        "text": "苏轼与苏辙为兄弟，苏辙字子由。苏轼《水调歌头·明月几时有》题序中的“兼怀子由”，是理解二人手足关系与作品寄意的直接文本线索。",
        "source_locator": f"{DPM_BIO}；{TEXT_EDITION} 原作：《水调歌头·明月几时有》",
        "source_type": "institutional_and_primary",
        "evidence_level": "A",
        "period": "北宋",
        "topics": ["苏辙", "兄弟", "子由"],
        "keywords": ["苏轼", "苏辙", "子由", "兄弟", "三苏", "水调歌头"],
    },
    {
        "chunk_id": "sushi-v2-arts",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "苏轼的文学、书法与绘画",
        "text": "故宫词条将苏轼概括为文学家、书法家、画家；其传世书迹包括《前赤壁赋》《黄州寒食诗帖》等。讨论艺术史时，宜把作品文本、书迹实物和后世风格概括分开说明。",
        "source_locator": DPM_BIO,
        "source_type": "institutional_biography",
        "evidence_level": "B",
        "period": "北宋",
        "topics": ["书法", "绘画", "文学"],
        "keywords": ["宋四家", "黄州寒食诗帖", "前赤壁赋", "书法", "画竹"],
    },
    {
        "chunk_id": "sushi-v2-collection",
        "character_id": "sushi",
        "namespace": "sushi_verified_v1",
        "title": "故宫苏轼相关藏品与研究视角",
        "text": "故宫博物院以书画、碑帖、器物、古籍善本等材料呈现苏轼的交游与时代、文学创作、书法艺术、生活情趣等面向。对于“某件文物是否为苏轼真迹”这类问题，必须以具体馆藏著录为准。",
        "source_locator": DPM_EXHIBITION,
        "source_type": "institutional_exhibition",
        "evidence_level": "B",
        "period": "2020年展览资料",
        "topics": ["故宫", "文物", "书画"],
        "keywords": ["故宫", "展览", "馆藏", "真迹", "书画"],
    },
    primary(
        "sushi-v2-shuidiao-preface", "水调歌头·明月几时有",
        "题序明言“丙辰中秋，欢饮达旦，大醉，作此篇，兼怀子由”。因此这首词的中秋场景与对苏辙的怀念，都有作品题序可据；不应把它泛化成单纯的“励志词”。",
        ["宋词", "中秋", "苏辙"], ["水调歌头", "明月几时有", "子由", "中秋", "苏辙"], "1076年"
    ),
    primary(
        "sushi-v2-shuidiao-moon", "水调歌头·明月几时有",
        "词中由问月、欲归与“何似在人间”展开，结尾以“人有悲欢离合，月有阴晴圆缺”并置人事和月相。讲解时可说明它先承认缺憾，再提出相隔而共月的祝愿。",
        ["宋词", "月亮", "离别"], ["但愿人长久", "千里共婵娟", "悲欢离合", "月有阴晴圆缺"], "1076年"
    ),
    primary(
        "sushi-v2-chibi-water", "前赤壁赋",
        "《前赤壁赋》以壬戌七月泛舟赤壁开篇，清风、江水、明月构成具体游赏场景。它不是单纯写景：文章随后让客人的历史感慨与“苏子”的回应形成对话结构。",
        ["赤壁赋", "黄州", "山水"], ["前赤壁赋", "赤壁", "泛舟", "清风", "明月"], "1082年"
    ),
    primary(
        "sushi-v2-chibi-change", "前赤壁赋",
        "文中以水月说明“变”与“不变”的观看角度：从变动处看，天地不能停留；从不变处看，物与我皆无尽。它提供的是文本中的思辨结构，不宜简化为否认现实困顿。",
        ["赤壁赋", "哲思", "时间"], ["逝者如斯", "水与月", "变与不变", "无尽藏"], "1082年"
    ),
    primary(
        "sushi-v2-chibi-ownership", "前赤壁赋",
        "文中“物各有主”之后转向江上清风、山间明月，强调感官可得而无需占有。解释这一段时，应保留它在友人对话与江上夜游中的语境。",
        ["赤壁赋", "自然", "占有"], ["物各有主", "清风", "明月", "取之无禁"], "1082年"
    ),
    primary(
        "sushi-v2-houchibi", "后赤壁赋",
        "《后赤壁赋》仍写赤壁夜游，但气氛转为冬夜登临、孤鹤与梦境的奇峭经验。与同题前篇并读时，可比较两篇的季节、叙事节奏与想象方式，不要把两篇混成同一次游览。",
        ["赤壁赋", "黄州", "后赤壁赋"], ["后赤壁赋", "冬夜", "孤鹤", "赤壁"], "1082年"
    ),
    primary(
        "sushi-v2-niannujiao", "念奴娇·赤壁怀古",
        "词由“大江东去”起兴，经过赤壁与周瑜的历史想象，落到“人生如梦，一尊还酹江月”。这里的赤壁是文学性历史空间；讲解时要区分词中艺术想象与史实考据。",
        ["宋词", "赤壁", "怀古"], ["念奴娇", "赤壁怀古", "周瑜", "大江东去", "人生如梦"], None
    ),
    primary(
        "sushi-v2-jiangchengzi", "江城子·乙卯正月二十日夜记梦",
        "词以“十年生死两茫茫”写悼亡，梦中相见与醒后无处可话共同构成情感张力。它的核心是具体的哀思与时间感，不能只贴上“豪放”标签。",
        ["宋词", "悼亡", "梦"], ["江城子", "十年生死", "悼亡", "王弗", "记梦"], "1075年"
    ),
    primary(
        "sushi-v2-dingfengbo", "定风波·莫听穿林打叶声",
        "词从途中遇雨写起，以“何妨吟啸且徐行”与“也无风雨也无晴”收束。它写的是一次风雨中的自我调节，解释时可谈从容，但不应把它拔高为对一切困境都无感。",
        ["宋词", "风雨", "黄州"], ["定风波", "莫听穿林打叶声", "一蓑烟雨", "也无风雨也无晴"], None
    ),
    primary(
        "sushi-v2-xilinbi-viewpoint", "题西林壁",
        "诗以“横看成岭侧成峰，远近高低各不同”写观看位置改变而山形不同，末句归结为“只缘身在此山中”。它适合讨论认识的视角与局限，但属于由庐山经验引出的诗性表达。",
        ["诗歌", "庐山", "认识"], ["题西林壁", "庐山", "横看成岭", "身在此山中"], None
    ),
    primary(
        "sushi-v2-xihu", "饮湖上初晴后雨二首·其二",
        "诗先写西湖晴雨皆宜，再以西子作比。“欲把西湖比西子，淡妆浓抹总相宜”是以人物妆容转写湖光的修辞，不是关于西施生平的叙述。",
        ["诗歌", "西湖", "比喻"], ["饮湖上初晴后雨", "西湖", "西子", "淡妆浓抹"], None
    ),
    primary(
        "sushi-v2-huichong", "惠崇春江晚景二首·其一",
        "诗从竹外桃花、春江水暖、蒌蒿芦芽等景物次第展开，末句“正是河豚欲上时”把画面推向时令感。它是题画诗，讨论时应同时注意画题与诗中补出的时间想象。",
        ["诗歌", "题画", "春天"], ["惠崇春江晚景", "竹外桃花", "春江水暖", "河豚"], None
    ),
    primary(
        "sushi-v2-wanghulou", "六月二十七日望湖楼醉书五首·其一",
        "诗以黑云、白雨、跳珠、卷地风与水天相接的湖面连缀出骤雨过程。它适合分析动词和色彩如何制造速度感，而非只将其当作西湖景点介绍。",
        ["诗歌", "西湖", "暴雨"], ["望湖楼醉书", "黑云翻墨", "白雨跳珠", "卷地风"], None
    ),
    primary(
        "sushi-v2-zengliujingwen", "赠刘景文",
        "诗从“荷尽”“菊残”写晚秋，转以“橙黄橘绿时”点出一年中仍有可珍重的时节。它是赠友诗，理解“擎雨盖”“傲霜枝”时应先回到季节与赠答语境。",
        ["诗歌", "秋天", "赠答"], ["赠刘景文", "荷尽", "菊残", "橙黄橘绿"], None
    ),
    primary(
        "sushi-v2-mianchi", "和子由渑池怀旧",
        "诗以“人生到处知何似，应似飞鸿踏雪泥”起兴，将行迹、偶遇与旧迹难寻联系起来。它是和苏辙之作，主题不是宿命论，而是行旅中对人生痕迹的追想。",
        ["诗歌", "苏辙", "人生"], ["渑池怀旧", "飞鸿踏雪泥", "子由", "人生"], None
    ),
    primary(
        "sushi-v2-busuanzi", "卜算子·黄州定慧院寓居作",
        "词中“缺月挂疏桐”“缥缈孤鸿影”等意象写夜深人静中的孤独感，末以“拣尽寒枝不肯栖”收束。解读“孤鸿”时可说明它是词中的自我投射，不应当作传记事实。",
        ["宋词", "黄州", "孤独"], ["卜算子", "黄州定慧院", "缺月", "孤鸿", "寒枝"], None
    ),
    primary(
        "sushi-v2-linjiangxian", "临江仙·夜归临皋",
        "词先写“夜饮东坡醒复醉”的归途，再以“小舟从此逝，江海寄余生”收束。后句常被后人提炼为旷达姿态，但在词中仍连着酒醒、夜归与自我安顿的具体情境。",
        ["宋词", "黄州", "夜归"], ["临江仙", "夜归临皋", "夜饮东坡", "江海寄余生"], None
    ),
    primary(
        "sushi-v2-huanxisha", "浣溪沙·游蕲水清泉寺",
        "词写清泉寺兰溪西流，并以“谁道人生无再少？门前流水尚能西”反问，末句“休将白发唱黄鸡”。它借自然方向反转激发对人生时序的回应，不等于否认衰老。",
        ["宋词", "蕲水", "时间"], ["浣溪沙", "清泉寺", "门前流水尚能西", "黄鸡"], None
    ),
    primary(
        "sushi-v2-chengtian", "记承天寺夜游",
        "文首明记元丰六年十月十二日夜，苏轼往承天寺寻张怀民；月色被写成积水、藻荇交横。它篇幅短而结构完整，既有清景，也有“闲人”的自我界定。",
        ["散文", "黄州", "月夜"], ["记承天寺夜游", "张怀民", "元丰六年", "藻荇", "闲人"], "1083年"
    ),
    primary(
        "sushi-v2-shizhongshan", "石钟山记",
        "文章围绕石钟山得名的不同说法展开，批评仅凭旧说而不实察的做法，并写亲自夜探。它可用于讨论苏轼重视见闻互证的写作姿态，但不能把它直接等同于现代科学方法。",
        ["散文", "考察", "石钟山"], ["石钟山记", "事不目见耳闻", "实察", "夜探"], None
    ),
    primary(
        "sushi-v2-chaorantai", "超然台记",
        "文中提出“凡物皆有可观，苟有可观，皆有可乐”，随后说明乐不只取决于外在得失。它适合解释“超然”并非逃避现实，而是一种观看与安顿心境的方式。",
        ["散文", "超然", "人生"], ["超然台记", "凡物皆有可观", "可乐", "得失"], None
    ),
    primary(
        "sushi-v2-fangheting", "放鹤亭记",
        "文章写徐州张天骥养鹤、放鹤与归鹤，兼及亭、山与人事。回答时应把“鹤”的象征意味同具体人物和地方叙事分开，不把文学描写误作自然观察记录。",
        ["散文", "徐州", "鹤"], ["放鹤亭记", "徐州", "张天骥", "鹤"], None
    ),
    primary(
        "sushi-v2-hanshi", "黄州寒食诗帖",
        "《黄州寒食诗帖》的诗文内容写寒食时的困顿感受；故宫词条将其列为苏轼传世书迹。谈它时应分别说明：诗作文本、书法作品和后世对其书风的评价是三个层次。",
        ["书法", "黄州", "寒食"], ["黄州寒食诗帖", "寒食", "书法", "黄州"], None
    ),
    primary(
        "sushi-v2-writing", "答谢民师书",
        "此信谈论文之道，强调文章应有充实的积累与自然的发用。若讨论苏轼写作观，可依据具体书信文本，不要把后世概括直接当成他的原话。",
        ["散文", "写作", "书信"], ["答谢民师书", "作文", "文章", "写作观"], None
    ),
]
