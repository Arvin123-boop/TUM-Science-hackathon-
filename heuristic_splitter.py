import fitz  # PyMuPDF
import os
import re
from pathlib import Path

# --- 可配置的规则 ---

# 1. 首页关键词列表和它们的权重
# 权重越高的词，越能证明这是一个首页
KEYWORDS = {
    # 德语
    "Rechnung": 10, "Lieferschein": 10, "Bestellung": 10, "Gutschrift": 10,
    "Auftragsbestätigung": 10, "Proforma": 8, "Mahnung": 8,
    # 英语
    "Invoice": 10, "Delivery Note": 10, "Order": 10, "Credit Note": 10,
    "Quotation": 8, "Statement": 8,
    # 中文
    "发票": 10, "送货单": 10, "订单": 10, "报价单": 8, "收据": 8, "账单": 8
}

# 2. 用于检测 "第1页" 的正则表达式
# (case-insensitive)
PAGE_1_PATTERNS = [
    re.compile(r"page\s*1\s*/", re.IGNORECASE),
    re.compile(r"page\s*1\s*of", re.IGNORECASE),
    re.compile(r"seite\s*1\s*/", re.IGNORECASE),
    re.compile(r"seite\s*1\s*von", re.IGNORECASE),
    re.compile(r"第\s*1\s*页", re.IGNORECASE)
]
PAGE_1_MATCH_SCORE = 15  # 匹配到 "第1页" 模式给予非常高的分数

# 3. 判断为首页的分数阈值
# 如果一页的总分超过这个值，就被认为是首页
SCORE_THRESHOLD = 12

def is_start_page(page_text: str) -> bool:
    """
    根据一系列启发式规则，判断一个页面是否为新文档的首页。
    """
    # 我们只分析页面的开头部分，因为首页信息通常在这里，这样更快
    header_text = page_text[:800]
    
    score = 0
    
    # 规则1: 检查关键词
    for keyword, weight in KEYWORDS.items():
        if keyword.lower() in header_text.lower():
            score += weight
            # print(f"  - Found keyword '{keyword}', score is now {score}")

    # 规则2: 检查页码模式
    for pattern in PAGE_1_PATTERNS:
        if pattern.search(header_text):
            score += PAGE_1_MATCH_SCORE
            # print(f"  - Found page 1 pattern, score is now {score}")
            break # 找到一个就够了
            
    return score >= SCORE_THRESHOLD

def split_pdf_heuristically(pdf_path: Path, output_dir: Path):
    """
    使用启发式规则，将单个PDF文件拆分成多个txt文件。
    """
    print(f"\n🚀 正在快速扫描: {pdf_path.name}")
    
    doc = fitz.open(pdf_path)
    if not doc.page_count:
        print(f"  - 文件为空，已跳过。")
        return

    doc_counter = 0
    current_doc_pages = []

    for i, page in enumerate(doc):
        page_num = i + 1
        page_text = page.get_text("text")

        # 第一页总是新文档的开始
        if i == 0 or is_start_page(page_text):
            # 如果我们已经收集了一些页面，先把它们保存下来
            if current_doc_pages:
                doc_counter += 1
                output_filename = f"{pdf_path.stem}_doc_{doc_counter:03d}.txt"
                with open(output_dir / output_filename, 'w', encoding='utf-8') as f:
                    f.write("\n\n--- Page Break ---\n\n".join(current_doc_pages))
                print(f"  ✅ 已保存文档 {doc_counter:03d}")

            # 开始收集新文档
            current_doc_pages = [page_text]
        else:
            # 继续添加到当前文档
            current_doc_pages.append(page_text)
    
    # 保存最后一个文档
    if current_doc_pages:
        doc_counter += 1
        output_filename = f"{pdf_path.stem}_doc_{doc_counter:03d}.txt"
        with open(output_dir / output_filename, 'w', encoding='utf-8') as f:
            f.write("\n\n--- Page Break ---\n\n".join(current_doc_pages))
        print(f"  ✅ 已保存文档 {doc_counter:03d}")

    print(f"  🎉 完成! {pdf_path.name} 被拆分成了 {doc_counter} 个文档。")
    doc.close()

def main():
    """主函数"""
    print("=== PDF 快速启发式拆分器 ===")
    
    pdf_dir = Path("data")
    output_dir = Path("data/output_split")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_files = sorted(pdf_dir.glob("batch_*.pdf"))
    if not pdf_files:
        print(f"\n错误: 在 '{pdf_dir.absolute()}' 中未找到 'batch_*.pdf' 文件。")
        return
        
    start_time = time.time()
    for pdf_path in pdf_files:
        split_pdf_heuristically(pdf_path, output_dir)
        
    end_time = time.time()
    
    print(f"\n\n✨ === 全部处理完成！ ===")
    print(f"所有拆分后的文件均保存在: {output_dir.absolute()}")
    print(f"总耗时: {end_time - start_time:.2f} 秒")

if __name__ == "__main__":
    # 我们需要导入time模块
    import time
    main() 