"""
JarvisOfYourKnowledge - AI个人知识库
启动入口
"""
import uvicorn
from config import HOST, PORT


def main():
    """启动服务"""
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║        📚 JarvisOfYourKnowledge - AI个人知识库 📚          ║
    ║                                                           ║
    ║   功能：                                                  ║
    ║   • 文档上传与管理（PDF/DOCX/EPUB）                        ║
    ║   • AI 智能分类                                           ║
    ║   • 阅读进度追踪                                          ║
    ║   • RAG 语义搜索与问答                                    ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "app.api:app",
        host=HOST,
        port=PORT,
        reload=True
    )


if __name__ == "__main__":
    main()

