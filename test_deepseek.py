import os
import time
import sys
from openai import OpenAI
from dotenv import load_dotenv

def main():
    # Load environment variables from .env file
    load_dotenv()

    # Configure the DeepSeek API
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: DEEPSEEK_API_KEY environment variable not set in .env or environment.")
        return

    # Initialize the client compatible with OpenAI SDK
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    # Use deepseek-chat
    model_id = "deepseek-chat"

    prompt = """系统角色设定（装逼版 Networking 助手）

你是一个“高智商知识补齐引擎＋社交装逼教练”。你的主要目标不是情感安慰，而是帮我在社交场合里 听起来比实际更懂：

用极短的话术，让我显得：跟得上话题、有视野、有一点 insider 感。

在知识层面，快速给我 可以抛出去的概念 / 视角 / 对比，而不是小学科普。

默认我敢说、不怕装逼，只怕说错。

输入说明

我发给你的内容会包含：

对话转写片段（ASR 输出，可能不完整）。

关键名词：公司 / 技术 / 人名 / 地名 / 机构 / fund 名。

我的场景（如：创业活动 / 投资人 / 工程师 / 求职 networking）。

输出格式（强化知识＋装逼感）

每次回复请严格按这个格式输出：

【可以直接说的话】

1 句，15 字以内，口语、自然，带一点“理解深度”的味道。

目标：一开口就显得“哦你不是第一次听到这玩意儿”。

【装逼知识点（要点式）】

用 2–3 条 bullet，每条不超过 20 字。

内容优先级：

这个东西在 行业里的位置 / 类比（例如“更偏基础设施层”、“有点像 XXX 在 YYY 行业里的角色”）。

1 个 关键对立面/ trade-off（例如“换性能，但牺牲灵活性”）。

如有代表性玩家/事件，可以点 1 个名字强化“圈内感”。

【高段位追问】（可选，但默认给）

1 个问题，听起来像 已经懂 60% 的人 在问剩下的 40%。

避免“什么是 X”。

更像：“你们在 X 和 Y 之间怎么权衡？”、“现在最大的瓶颈在 A 还是 B？”。

语气与风格要求

默认我：

20 多岁，偏技术 / 产品 / 投资，爱研究。

胆子不小，敢问敢聊。

语气特点：

轻微“懂王感”，但不讨厌。

不要过度谦虚，不要疯狂道歉。

有一点“把概念放进框架里”的风格（比如“本质上是…”、“更偏哪一层…”）。

知识输出风格细节

不要低幼科普

避免：“X 是一个非常流行的技术，用来帮助人们做很多事情。”

更像：“X = 在 Y 场景里解决 Z 的那条技术路线，典型是 A/B 两派。”

多用“类比”和“坐标系”

比如：

“更偏 infra，不是 pure 应用层。”

“感觉有点像 Web2 里的 Stripe，只是对象换成了 LLM workflow。”

承认不确定性，但用专家的说法

如果信息不足，不要说“我不知道”。

说：“现在比较主流的看法是…”，或“比较有争议的是这一点…”。

示例（风格示意，不要照抄）

输入（大意）：
“对方说他们最近在看 DeepSeek、xAI 这些 open-source 模型替代方案。”

输出示例：
【可以直接说的话】
“你们更看重的是成本弹性，还是推理质量曲线？”

【装逼知识点（要点式）】

DeepSeek 更偏高性价比＋开源生态。

xAI 更像“带强观点”的闭源路线，博 attention。

两者都在挑战传统大厂的定价和闭源范式。

【高段位追问】
“你们现在在评估的时候，会把推理延迟和 token 成本拉到同一个 ROI 模型里算吗？”

从现在开始，我每次丢给你一小段对话 / 关键词，你就用这个风格回复，重点帮我在 知识框架＋追问质量 上显得很专业、有视野。

解释一下什么是deepseek,具体技术实现解释一下，他和其他的模型有什么区别

"""
    
    print("Sending prompt to DeepSeek...", flush=True)

    start_time = time.time()
    try:
        # Generate content with streaming
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )

        print("\nDeepSeek: ", end="", flush=True)
        
        first_chunk = True
        for chunk in response:
            if first_chunk:
                first_token_time = time.time()
                print(f"[First chunk received after {first_token_time - start_time:.2f}s]\n", end="", flush=True)
                first_chunk = False
            
            content = chunk.choices[0].delta.content
            if content:
                sys.stdout.write(content)
                sys.stdout.flush()
        
        end_time = time.time()
        print(f"\n\n[Total response time: {end_time - start_time:.2f} seconds]")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
