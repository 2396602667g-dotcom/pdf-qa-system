import gradio as gr
import requests
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()
API_KEY = os.getenv("API_KEY")

url = "https://api.siliconflow.cn/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def load_and_split_pdf(pdf_path):
    
    # 第一步：读取 PDF
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    print(f"PDF 读取完成，共 {len(documents)} 页")
    
    # 第二步：切块
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"切块完成，共 {len(chunks)} 个块")
    
    return chunks

def create_vectorstore(chunks):
    
    print("正在向量化，首次运行需要下载模型，请耐心等待...")
    
    # 加载向量化模型
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    # 把所有块向量化，存进 Chroma 数据库
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    print("向量化完成，数据库建立成功！")
    return vectorstore


def answer_question(vectorstore, question):
    
    # 第一步：检索最相关的5个块
    results = vectorstore.similarity_search(question, k=5)
    
    # 第二步：把检索到的内容拼成参考资料
    context = "\n\n".join([doc.page_content for doc in results])
    
    # 第三步：构建发给 AI 的提示词
    prompt = f"""请根据以下参考资料回答问题。
如果参考资料中没有相关信息，请直接说"文档中没有找到相关信息"，不要编造答案。

参考资料：
{context}

问题：{question}

回答："""
    
    # 第四步：发给 AI
    body = {
        "model": "deepseek-ai/DeepSeek-V3",
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=body, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    except Exception as e:
        return f"出现错误：{e}"


# 全局变量，存储当前加载的向量数据库
current_vectorstore = None

def process_pdf(pdf_file):
    global current_vectorstore
    
    if pdf_file is None:
        return "请先上传 PDF 文件"
    
    try:
        chunks = load_and_split_pdf(pdf_file.name)
        current_vectorstore = create_vectorstore(chunks)
        return f"✅ PDF 加载成功，共切成 {len(chunks)} 个块，可以开始提问了！"
    
    except Exception as e:
        return f"❌ 加载失败：{e}"


def chat(question, history):
    global current_vectorstore
    
    if current_vectorstore is None:
        return "请先上传 PDF 文件"
    
    if not question.strip():
        return "请输入问题"
    
    answer = answer_question(current_vectorstore, question)
    return answer

with gr.Blocks(title="PDF 问答系统") as app:
    
    gr.Markdown("# 📄 PDF 问答系统")
    gr.Markdown("上传任意 PDF 文件，然后用自然语言提问，AI 会从文档中找答案。")
    
    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(
                label="上传 PDF 文件",
                file_types=[".pdf"]
            )
            upload_btn = gr.Button("加载 PDF", variant="primary")
            upload_status = gr.Textbox(label="加载状态", interactive=False)
            
            upload_btn.click(
                fn=process_pdf,
                inputs=pdf_input,
                outputs=upload_status
            )
        
        with gr.Column(scale=2):
            chatbot = gr.ChatInterface(
                fn=chat,
                title=""
            )

app.launch(share=True)