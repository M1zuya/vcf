#!/usr/bin/env python3
"""
快速测试 XTTS-v2 初始化是否成功
"""

import os
import sys

os.environ['TTS_ENGINE'] = 'xtts'
os.environ['TTS_DEVICE'] = 'cuda:3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("测试 XTTS-v2 初始化...")
print("=" * 60)

try:
    from asr_tts2 import _init_xtts
    
    print("\n开始初始化...")
    _init_xtts()
    
    print("\n✅ 初始化成功！")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ 初始化失败: {e}")
    print("=" * 60)
    import traceback
    traceback.print_exc()
    sys.exit(1)
