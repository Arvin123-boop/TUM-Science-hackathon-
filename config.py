# 处理配置
PROCESSING_CONFIG = {
    "delay_between_requests": 0.2,  # Ollama请求间隔（秒）
    "text_limit": 2000,  # 发送给LLM的文本长度限制
}

# 提示词模板
PROMPT_TEMPLATES = {
    "default": """请分析以下PDF页面内容，判断这一页是否是一个新文档（如发票、送货单、订单等）的首页。

页面信息：第 {page_num} 页（共 {total_pages} 页）

页面内容：
{page_text}

请仔细分析以下特征来判断是否为文档首页：
1. 是否包含文档类型标识（如"发票"、"Rechnung"、"送货单"、"Lieferschein"等）
2. 是否包含文档编号、客户信息、日期等首页特有信息
3. 是否看起来像是一个完整文档的开始

请只回答 "是" 或 "否"。
回答："""
}

# 文档类型关键词 (保留，可用于未来可能的本地规则增强)
DOCUMENT_KEYWORDS = {
    "german": [
        "Rechnung", "Lieferschein", "Bestellung", "Auftrag", "Angebot",
        "Gutschrift", "Mahnung", "Zahlungsaufforderung"
    ],
    "chinese": [
        "发票", "送货单", "订单", "报价单", "收据", "账单", "合同", "协议"
    ],
    "english": [
        "Invoice", "Delivery Note", "Order", "Quotation", "Receipt",
        "Bill", "Contract", "Agreement"
    ]
} 