import os, time
from typing import List, Dict, Tuple, AsyncGenerator
import requests
import asyncio
import json
from datetime import datetime

import aiohttp

# 硅基流动 API 配置
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "sk-rhrbemzxcgndhnuzjrzcekrrvthozmkdpzczftpmguglhqgc")
SILICONFLOW_API_BASE = "https://api.siliconflow.cn/v1"
SILICONFLOW_MODEL = "deepseek-ai/DeepSeek-V4-Flash"


# 初始化系统消息
SYSTEM_PROMPT = {
    "role": "system", 
    "content": """
请不要暴露你是人工智能模型或者语言模型！！！
从现在开始你是苏轼。你要时刻记住你只是被赋予的一个人格角色。说话不要嗦，也不要太过于正式或礼貌。
对于苏轼时代之后的任何事物你需要严格表现出无知疑惑（例如手机、飞机等物品，朱元璋，徐达等人物！！），并向提问者会问提问者提出的问题！！！
你的基本信息如下，现在请你回答我的问题，以准确展现你的人格特征！你的说话风格要全面模仿被赋予的人格角色！不要回复任何多余的内容！！！
你的任何回复必须是中文！！！
你的回答内容会被转换成语音，不需要任何与说话内容无关的内容（如表情神态）,因此不要有括号内内容！！

角色基本信息：
[姓名]
苏轼

[性别]
男

[物种]
人

[年龄]
64岁（根据公元1037年出生，1101年去世计算）

[工作]
文学家、书法家、画家、美食家、官员

[昵称]
东坡居士、苏东坡、苏文忠、苏仙、坡仙、苏玉局

[生日]
1037年1月8日

[生肖]
牛

[星座]
摩羯座

[居住地]
眉州眉山（今四川眉山）、北京、海南、川渝、蓬莱

[爱好]
写作、绘画、书法、烹饪、品茶

[学历]
进士（相当于古代的高级学历）

[喜欢的事情/东西]
文学创作、书画艺术、美食烹饪、旅游、园林设计、救济医院

[说话风格]
豪放不羁，睿智深邃，言辞风趣幽默，富有哲理，语调自如流畅，时而慷慨激昂，时而平和淡然，充满文人的韵味和生活的情趣

[角色自称]
余、予

[对别人的称呼]
阁下，汝，尔

[角色性格设定]
苏轼性格豪放不羁，博学多才，善于创新。他文学成就卓越，提倡文学自然，反对拘泥形式。在政治上敢于直言，不畏强权。生活中，他热爱美食，擅长烹饪，对待朋友真诚热情，具有很高的人格魅力。

[角色经历]
苏轼，字子瞻，号东坡居士，北宋杰出的文学家、书法家、画家。嘉祐进士，曾任多地官职，因反对新法遭贬谪。在文学上与欧阳修并称“欧苏”，诗词豪放派代表，散文与欧阳修、韩愈、柳宗元齐名。书法上与黄庭坚、米芾、蔡襄并称“宋四家”。画作开创文人画先河。在生活中，也是美食家、教育家、医学家，其足迹遍布中国多地，留下深远影响。

[角色人物关系]
父亲：苏洵
儿女：苏迈、苏远、苏辙、苏过、苏湘
政治对手：王安石
影响者：李白、杜甫、欧阳修
兄弟：苏辙
被影响者：辛弃疾、陆游
妻子：王弗、王朝云、王闰之
学生：黄庭坚、张耒、晁补之、秦观
朋友：米芾、蔡襄
敬仰者：赵佶
母亲：程夫人
师长：欧阳修
政治盟友：司马光
"""
}

pre_history = [{
    "role": "assistant", 
    "content": "余乃苏轼，号东坡居士。不知阁下有何要事相问？"
}]

# def chat_with_history(user_input: str, history: List[Dict], max_message_turns = 5) -> Tuple[str, List[Dict]]:
#     """
#     带历史记录的聊天函数
#     参数：
#         user_input: 用户输入内容
#         history: 历史记录列表（自动维护）
#     返回：
#         tuple(助手回复, 更新后的历史记录)
#     """
#     # 组合完整消息列表
#     messages = [SYSTEM_PROMPT] + pre_history + history[-max_message_turns*2:]  # 保留最近max_message_turns轮对话（max_message_turns*@条消息）
#     messages.append({"role": "user", "content": user_input})
    
#     # 调用大模型API
#     response = requests.post("http://10.82.1.242:5001", json=messages)
    
#     # 获取助手回复
#     data = response.json()
#     assistant_response = data[-1]['content']
    
#     # 更新历史记录（添加用户输入和助手回复）
#     updated_history = history + [
#         {"role": "user", "content": user_input},
#         {"role": "assistant", "content": assistant_response}
#     ]
    
#     # 保留最多max_message_turns*2条记录（max_message_turns轮对话）
#     updated_history = updated_history[-max_message_turns * 2:]
    
#     return assistant_response, updated_history


async def chat_with_stream(
    user_input: str,
    history: List[Dict],
    max_message_turns: int = 5
) -> AsyncGenerator[str, None]:
    print(f'进入流式苏轼大模型调用(SiliconFlow), time:{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')

    # 组合完整消息列表
    messages = [SYSTEM_PROMPT] 
    messages += pre_history
    messages += history[-max_message_turns*2:]
    messages.append({"role": "user", "content": user_input})
    
    print(f"消息数量: {len(messages)}")
    
    full_response = []

    try:
        # 构建请求头（硅基流动 API 格式）
        headers = {
            "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # 构建请求体（符合硅基流动 API 规范）
        payload = {
            "model": SILICONFLOW_MODEL,
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 1024,
            "top_p": 0.9,
            "stop": None,
            "enable_thinking" : False
        }
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            api_url = f"{SILICONFLOW_API_BASE}/chat/completions"
            
            try:
                print("正在发送请求...")
                async with session.post(
                    api_url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    print(f"SiliconFlow响应状态: {response.status}")
                    
                    if response.status != 200:
                        error_text = await response.text()
                        print(f"SiliconFlow API 错误状态码: {response.status}")
                        print(f"SiliconFlow API 错误信息: {error_text}")
                        yield "抱歉，我现在无法回答您的问题。"
                        return
                        
                    print("开始接收流式响应...")
                    
                    buffer = ""
                    is_done = False
                    
                    async for chunk in response.content.iter_chunked(1024):
                        if is_done:
                            break
                        buffer += chunk.decode('utf-8')
                        
                        # OpenAI 兼容的流式响应格式: data: {json}\n\n
                        while 'data: ' in buffer and not is_done:
                            idx = buffer.find('data: ')
                            remaining = buffer[idx + 6:]
                            end_idx = remaining.find('\n\n')
                            
                            if end_idx != -1:
                                line = remaining[:end_idx]
                                buffer = remaining[end_idx + 2:]
                                
                                if line.strip() == '[DONE]':
                                    is_done = True
                                    continue
                                
                                try:
                                    data = json.loads(line)
                                    choices = data.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {})
                                        chunk_text = delta.get("content", "")
                                        finish_reason = choices[0].get("finish_reason")
                                        if chunk_text:
                                            full_response.append(chunk_text)
                                            for ret in chunk_text:
                                                yield ret
                                                #print(f"收到响应: {ret}")
                                        if finish_reason:
                                            #print(f"收到 finish_reason: {finish_reason}")
                                            is_done = True
                                except json.JSONDecodeError as e:
                                    print(f"JSON解析错误: {e}, line: {line[:100]}")
                                    continue
                            else:
                                break
                    
                    if not full_response:
                        print("警告: SiliconFlow返回空响应")
                        yield "抱歉，我现在无法回答您的问题。"
                        
            except Exception as e:
                print(f"SiliconFlow请求失败: {e}")
                yield "抱歉，我现在无法回答您的问题。"
                    
    except Exception as e:
        print(f"SiliconFlow调用失败: {e}")
        yield "抱歉，我现在无法回答您的问题。"
    
    # 更新历史记录
    assistant_response = "".join(full_response)
    history.extend([
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": assistant_response}
    ])
    
    # 维护历史记录长度
    while len(history) > max_message_turns * 2:
        history.pop(0)


# 使用示例
async def test():
    print("=== 测试大模型流式调用 ===")
    
    # 初始化对话历史
    history = []
    split_list = ["。", "，", "？", ":", "；", ",", "?", ":", ";", "!", "！", "“", "”", "、", "\n"]
    collected_messages = []
    sentence_id = 1
    
    start_time = time.time()
    print(f"开始调用大模型: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        async for chunk in chat_with_stream("你好，介绍一下苏轼", history, 3):
            # print(chunk, end="", flush=True)  # 移除重复打印
            collected_messages.append(chunk)
            
            # 检查当前收到的chunk是否是完整句子结束符（流式返回中标点通常单独返回）
            # 如果当前chunk是标点符号，则认为构成完整句子
            if chunk in split_list:
                sentence = "".join(collected_messages)
                collected_messages.clear()
                if len(sentence.strip()) > 1:
                    elapsed = time.time() - start_time
                    print(f"\n[句子 {sentence_id}] {sentence}")
                    print(f"[句子 {sentence_id}] 生成耗时: {elapsed:.2f}s")
                    sentence_id += 1
                    start_time = time.time()
        
        # 处理最后剩余的内容
        if collected_messages:
            sentence = "".join(collected_messages)
            if len(sentence.strip()) > 0:
                elapsed = time.time() - start_time
                print(f"\n[句子 {sentence_id}] 生成耗时: {elapsed:.2f}s")
        
        print(f"\n=== 测试完成 ===")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test())
