# PDF 问答系统

上传任意 PDF 文件，用自然语言提问，AI 从文档中找答案。

## 使用方法

1. 克隆项目
git clone https://github.com/2396602667g-dotcom/pdf-qa-system.git
cd pdf-qa-system

2. 创建虚拟环境
python -m venv venv
venv\Scripts\activate

3. 安装依赖
pip install -r requirements.txt -i https://pypi.tsinghua.edu.cn/simple

4. 创建 .env 文件，填入你的 API Key
API_KEY=你的sk-密钥

5. 运行
python app.py
