import os
import time
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Optional
from openai import OpenAI

class OllamaPredictor:
    def __init__(self, model: str = "llama3:8b"):
        """
        初始化Ollama预测器，直接连接到本地Ollama服务。
        
        Args:
            model: 要使用的Ollama模型名称。
        """
        self.model = model
        # 连接到本地Ollama服务
        # 确保Ollama应用正在运行。
        self.client = OpenAI(
            base_url='http://127.0.0.1:11434/v1',
            api_key='ollama', # Ollama服务需要一个象征性的api_key
        )

    def create_prompt(self, current_page_text: str, previous_page_text: str, page_num: int, total_pages: int) -> str:
        """创建用于判断的、带有上下文感知能力的提示词"""
        
        # 为了节省token，我们只截取上一页的部分内容
        previous_text_snippet = previous_page_text[:1000] if previous_page_text else "无 (这是第一页)"
        current_text_snippet = current_page_text[:2000]

        return f"""你是一个极其严谨的文档分析专家。你的核心任务是判断一个给定的PDF页面是否为一个全新文档的首页。
**首要原则：保守判断。** 优先假设页面是连续的。只有在出现压倒性的证据表明这是一个全新、独立的文档时，才将其判断为"首页"。错误地将连续页判断为首页是不可接受的。

**页面信息:**
- **当前页面:** 第 {page_num} 页 / 共 {total_pages} 页

**上下文文本:**
- **上一页内容 (摘要):**
{previous_text_snippet}...

- **当前页内容 (摘要):**
{current_text_snippet}...

**分析指南与判断逻辑:**

1.  **这是一个新文档首页的【强有力证据】(必须满足至少一条):**
    - **核心主体变更**: 文档的主要发件人/公司（通常在页眉或最上方）与上一页**完全不同**。
    - **文档类型突变**: 页面突然出现了全新的、结构化的文档标识，如明确的"发票"、"订单确认"，且上一页完全没有这些信息。
    - **上下文完全重置**: 页面内容与上一页在主题、格式和关键信息（如订单号、客户名）上完全割裂，看起来是一个崭新的开始。

2.  **这是一个【非首页/连续页】的【强有力证据】:**
    - **内容延续**: 页面明显是上一页内容的延续，例如一个被分页的表格、列表或段落。
    - **条款与条件**: 页面主要包含大段的法律条款、隐私政策或标准说明文字。
    - **核心主体相同**: 页面的主要发件人/公司与上一页完全一致，即使其他细节（如页码）不同。
    - **微小变动**: 不要因为页码、日期或页脚的微小变化就判断为首页。这些是连续文档的正常特征。

3.  **特别注意的陷阱**:
    - **重复页面模式 (A-B-A-B)**: 警惕内容相似但并非新文档的重复格式。只有在**核心主体**（如发票号或公司名）明确改变时才算新文档。

**你的任务:**
严格遵循以上"保守判断"原则，分析当前页是否为一个**全新文档**的首页。

请只回答 "是" 或 "否"。
回答："""

    def predict_single_page(self, current_page_text: str, previous_page_text: str, page_num: int, total_pages: int) -> bool:
        """预测单个页面是否为首页"""
        prompt = self.create_prompt(current_page_text, previous_page_text, page_num, total_pages)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0
            )
            result = response.choices[0].message.content.strip().lower()
            
            # 解析结果
            is_start = "是" in result or "yes" in result or "true" in result
            print(f"  > 第 {page_num}/{total_pages} 页... 本地LLM预测: {'首页' if is_start else '非首页'}")
            return is_start
            
        except Exception as e:
            print(f"本地LLM调用出错 (第{page_num}页): {e}")
            return False
    
    def predict_batch(self, pages_data: List[Dict]) -> List[bool]:
        """批量预测多个页面"""
        results = []
        previous_page_text = ""
        for page_data in pages_data:
            current_page_text = page_data['text']
            is_start = self.predict_single_page(
                current_page_text=current_page_text,
                previous_page_text=previous_page_text,
                page_num=page_data['page_num'], 
                total_pages=page_data['total_pages']
            )
            results.append(is_start)
            previous_page_text = current_page_text # 更新上一页内容
            time.sleep(0.2) # 少量延迟
        return results

def process_pdf_with_ollama(pdf_path: Path, predictor: OllamaPredictor) -> Optional[Dict]:
    """使用Ollama处理单个PDF文件"""
    print(f"\n🚀 正在使用本地模型 {predictor.model} 分析: {pdf_path.name}")
    
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        if total_pages == 0:
            print(f"  > 文件 '{pdf_path.name}' 是空的，已跳过。")
            doc.close()
            return None

        pages_data = [{
            'page_num': i + 1,
            'total_pages': total_pages,
            'text': page.get_text("text")
        } for i, page in enumerate(doc)]
        
        predictions = predictor.predict_batch(pages_data)
        
        # 构建结果
        summary_points = []
        file_counter = 0
        output_text = ""
        
        for i, (page_data, is_start) in enumerate(zip(pages_data, predictions)):
            if is_start:
                file_counter += 1
                summary_points.append(f"- 文件 {file_counter} 从第 {page_data['page_num']} 页开始。")
            
            pred_info = "[本地LLM预测: 首页]" if is_start else "[本地LLM预测: 非首页]"
            output_text += f"\n--- 第 {page_data['page_num']} 页/{total_pages} | {pred_info} ---\n"
            output_text += page_data['text']
        
        doc.close()
        
        summary = (f"===================== 本地LLM分析摘要 =====================\n"
                   f"PDF文件: {pdf_path.name}\n"
                   f"使用模型: {predictor.model} (Ollama)\n"
                   f"共检测到 {file_counter} 个独立文件。\n" +
                   "\n".join(summary_points) +
                   f"\n========================================================\n\n")
        
        return {'summary': summary, 'body': output_text}
        
    except Exception as e:
        print(f"处理 {pdf_path.name} 时出错: {e}")
        return None

def main():
    """主函数"""
    print("=== 本地LLM驱动的PDF文档边界检测 (Ollama) ===")
    
    default_model = "llama3:8b"
    print("\n💡 已配置为使用本地Ollama服务。")
    print(f"  - 推荐模型: llama3:8b (综合), phi3:medium (轻量快速)")
    
    model = input(f"\n请输入Ollama模型名称 (直接回车使用默认: {default_model}): ").strip() or default_model
    
    try:
        predictor = OllamaPredictor(model=model)
        # 尝试连接Ollama服务
        predictor.client.models.list()
    except Exception as e:
        print(f"\n❌ 连接本地Ollama服务失败: {e}")
        print("\n请确保您已经完成以下操作:")
        print("  1. 已安装并正在运行Ollama应用。")
        print(f"  2. 已通过命令 `ollama run {model}` 下载了所需模型。")
        return
    
    pdf_dir = Path("data")
    output_dir = Path("data/output_llm")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_files = sorted(pdf_dir.glob("batch_*.pdf"))
    if not pdf_files:
        print(f"\n错误: 在 '{pdf_dir.absolute()}' 文件夹中未找到任何 'batch_*.pdf' 文件。")
        return
    
    print(f"\n找到 {len(pdf_files)} 个PDF文件，准备开始处理...")
    
    for pdf_path in pdf_files:
        result = process_pdf_with_ollama(pdf_path, predictor)
        
        if result:
            output_path = output_dir / f"{pdf_path.stem}_ollama_analysis.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(result['summary'])
                f.write(result['body'])
            print(f"  ✅ 分析报告已保存到: {output_path}")
    
    print(f"\n🎉 === 全部处理完成！ ===")
    print(f"所有结果均保存在: {output_dir.absolute()}")

if __name__ == "__main__":
    main() 