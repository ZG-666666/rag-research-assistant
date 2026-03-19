from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()


# 定义一个简单的结构化输出模型
class TestSchema(BaseModel):
    answer: str = Field(description="对问题的回答")
    status: bool = Field(description="是否成功")


def test():
    try:
        # 这里会自动读取你的 .env 配置
        llm = ChatOpenAI(model="meta/llama-3.3-70b-instruct")
        structured_llm = llm.with_structured_output(TestSchema)

        print(">>> 正在测试模型连接与结构化输出...")
        res = structured_llm.invoke("你好，请回答‘成功’并设置状态为 true")
        print(f">>> 模型返回结果: {res}")
        print("✅ 恭喜！模型和 API 配置完全没问题，支持 LangGraph 运行。")
    except Exception as e:
        print(f"❌ 出错了！错误类型: {type(e).__name__}")
        print(f"❌ 错误详情: {e}")
        print("\n💡 建议：检查 .env 里的 OPENAI_BASE_URL 和 KEY 是否匹配。")


if __name__ == "__main__":
    test()