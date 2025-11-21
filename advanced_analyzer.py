import os
import json
import time
import asyncio
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Optional
from openai import OpenAI, AsyncOpenAI

# --- 配置 ---
# 控制一次同时向Ollama发送多少个请求。
# 根据您的电脑配置调整。5-10是一个比较安全的值。
CONCURRENT_REQUESTS = 5 

class AdvancedOllamaAnalyzer:
    """
    一个先进的Ollama分析器，采用两阶段处理并支持异步并发。
    1. 智能提取页面摘要。
    2. 基于摘要进行文档边界检测。
    """
    def __init__(self, model: str = "llama3:8b"):
        self.model = model
        self.async_client = AsyncOpenAI(
            base_url='http://127.0.0.1:11434/v1',
            api_key='ollama',
        )

    async def _call_llm(self, prompt: str, is_json: bool = False) -> Optional[str]:
        """通用异步LLM调用函数"""
        try:
            messages = [{"role": "user", "content": prompt}]
            if is_json:
                response = await self.async_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
            else:
                response = await self.async_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=10,
                    temperature=0.0,
                )
            return response.choices[0].message.content.strip()
        except Exception as e:
            # 在并发环境中，单个错误不应中止整个流程
            print(f"  ❌ LLM调用出错: {e}")
            return None

    async def get_page_summary(self, page_text: str) -> Optional[Dict]:
        """
        第一阶段：为单个页面创建结构化摘要 (异步)。
        """
        prompt = f"""你是一个数据提取专家。请从以下PDF页面文本中提取关键信息，并以严格的JSON格式返回。

页面文本：
---
{page_text[:3500]}
---

请提取以下信息：
1.  `company_names`: 文本中出现的所有公司名称的列表 (list of strings)。
2.  `key_value_data`: 页面中所有的关键数据点，以键值对形式呈现 (object/dictionary)。例如："Invoice Number": "12345", "Date": "2023-10-27"。
3.  `text_summary`: 如果页面包含大段的条款、协议或描述性文本，请提供一个不超过50字的简短摘要。如果没有，则返回空字符串。

请严格按照以下JSON格式输出，不要包含任何额外的解释或Markdown标记：
{{
  "company_names": [],
  "key_value_data": {{}},
  "text_summary": ""
}}
"""
        response_text = await self._call_llm(prompt, is_json=True)
        if not response_text:
            return {"company_names": [], "key_value_data": {}, "text_summary": "摘要提取失败"}
        
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            print(f"  ❌ 无法解析LLM返回的JSON: {response_text}")
            return {"company_names": [], "key_value_data": {}, "text_summary": "JSON解析失败"}

    async def detect_start_from_summaries(self, current_summary: Dict, prev_summary: Optional[Dict]) -> bool:
        """
        第二阶段：基于摘要判断是否为首页 (异步)。
        """
        if not prev_summary:
            return True # 第一页总是首页

        prompt = f"""你是一个极其严谨的文档分析专家。你的任务是比较两个页面的结构化摘要，判断【当前页】是否为一个全新文档的首页。

**首要原则：保守判断。** 优先假设页面是连续的。只有在出现压倒性的证据时才判断为"首页"。

**上下文摘要:**
- **上一页摘要:**
{json.dumps(prev_summary, indent=2, ensure_ascii=False)}

- **当前页摘要:**
{json.dumps(current_summary, indent=2, ensure_ascii=False)}

**分析逻辑:**
1.  **比较 `company_names`**: 核心发件公司是否发生了明确变化？
2.  **比较 `key_value_data`**: 是否出现了新的、独立的文档编号（如发票号、订单号）？
3.  **内容流判断**: 当前页是否像是对上一页的补充（如条款、附录），还是一个全新的开始？

严格遵循"保守判断"原则，判断【当前页】是否为一个**全新文档**的首页。

请只回答 "是" 或 "否"。
回答："""
        
        response_text = await self._call_llm(prompt, is_json=False)
        if response_text:
            return "是" in response_text or "yes" in response_text.lower()
        return False

async def process_pdf(pdf_path: Path, analyzer: AdvancedOllamaAnalyzer) -> Optional[str]:
    """使用两阶段分析器处理单个PDF文件 (异步)"""
    print(f"\n🚀 开始处理: {pdf_path.name}")
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        if total_pages == 0:
            return None
        
        page_texts = [page.get_text("text") for page in doc]
        doc.close()

        # --- 第一阶段：并发提取所有页面的摘要 ---
        print(f"  [1/2] 正在并发提取 {total_pages} 个页面的摘要 (每次 {CONCURRENT_REQUESTS} 个)...")
        page_summaries = []
        for i in range(0, total_pages, CONCURRENT_REQUESTS):
            batch_texts = page_texts[i:i+CONCURRENT_REQUESTS]
            tasks = [analyzer.get_page_summary(text) for text in batch_texts]
            batch_summaries = await asyncio.gather(*tasks)
            page_summaries.extend(batch_summaries)
            print(f"    > 已完成 {min(i + CONCURRENT_REQUESTS, total_pages)}/{total_pages} 页的摘要提取...")

        # --- 第二阶段：并发进行边界检测 ---
        print(f"\n  [2/2] 正在并发检测文档边界...")
        detection_tasks = []
        for i in range(total_pages):
            current_summary = page_summaries[i]
            prev_summary = page_summaries[i-1] if i > 0 else None
            detection_tasks.append(analyzer.detect_start_from_summaries(current_summary, prev_summary))
        
        predictions = await asyncio.gather(*detection_tasks)
        
        # --- 第三阶段：生成报告 ---
        file_counter = sum(1 for p in predictions if p)
        
        # 构建报告头部
        report_lines = [
            f"===================== 高级分析报告 (并发版) =====================\n",
            f"PDF文件: {pdf_path.name}",
            f"使用模型: {analyzer.model}",
            f"共检测到 {file_counter} 个独立文件。\n",
            "========================================================\n"
        ]

        # 构建报告主体
        for i, (is_start, summary) in enumerate(zip(predictions, page_summaries)):
            pred_info = "[预测: 首页]" if is_start else "[预测: 连续页]"
            report_lines.append(f"\n--- 第 {i+1} 页 / {total_pages} | {pred_info} ---")
            report_lines.append(f"摘要信息:")
            report_lines.append(json.dumps(summary, indent=4, ensure_ascii=False))
        
        return "\n".join(report_lines)

    except Exception as e:
        print(f"处理 {pdf_path.name} 时发生严重错误: {e}")
        return None

async def main():
    """主函数 (异步)"""
    print("=== PDF高级并发分析器 (摘要 + 边界检测) ===")
    default_model = "llama3:8b"
    model = input(f"\n请输入Ollama模型名称 (回车使用默认: {default_model}): ").strip() or default_model
    
    # 用同步客户端检查连接
    try:
        sync_client = OpenAI(base_url='http://127.0.0.1:11434/v1', api_key='ollama')
        sync_client.models.list()
        print(f"✅ 成功连接到Ollama并找到模型: {model}")
    except Exception as e:
        print(f"\n❌ 连接本地Ollama服务失败: {e}\n请确保Ollama正在运行，并且模型 '{model}' 已下载。")
        return
    
    analyzer = AdvancedOllamaAnalyzer(model=model)
    pdf_dir = Path("data")
    output_dir = Path("data/output_summary_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_files = sorted(pdf_dir.glob("batch_*.pdf"))
    if not pdf_files:
        print(f"\n错误: 在 '{pdf_dir.absolute()}' 中未找到 'batch_*.pdf' 文件。")
        return
    
    for pdf_path in pdf_files:
        report_content = await process_pdf(pdf_path, analyzer)
        if report_content:
            output_path = output_dir / f"{pdf_path.stem}_analysis.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"  ✅ 分析报告已保存到: {output_path}")
    
    print(f"\n🎉 === 全部处理完成！ ===")
    print(f"所有报告均保存在: {output_dir.absolute()}")

if __name__ == "__main__":
    asyncio.run(main()) 