import os
from typing import Annotated, List, Union
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AICallableMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

# 1. 定义模拟的 SRE 工具
@tool
def get_server_logs(service_name: str):
    """查询指定服务的最新错误日志。"""
    # 模拟发现数据库连接超时的场景
    return f"ERROR: {service_name} - ConnectionTimeout: Could not connect to DB at 192.168.1.10:5432"

@tool
def restart_service(service_name: str):
    """重启指定服务以尝试修复临时性故障。"""
    return f"SUCCESS: {service_name} has been restarted."

@tool
def check_health(service_name: str):
    """检查服务健康状态。"""
    # 模拟重启后恢复正常
    return f"STATUS: {service_name} is now UP and RUNNING."

tools = [get_server_logs, restart_service, check_health]
model = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)

# 2. 定义 Agent 状态
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The messages in the conversation"]
    next_step: str

# 3. 定义节点逻辑
def diagnosis_node(state: AgentState):
    """诊断节点：负责分析问题并决定调用哪个工具"""
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

def tool_node(state: AgentState):
    """工具执行节点：执行模型要求的工具调用"""
    last_message = state['messages'][-1]
    results = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        selected_tool = {"get_server_logs": get_server_logs, 
                         "restart_service": restart_service, 
                         "check_health": check_health}[tool_name]
        obs = selected_tool.invoke(tool_call["args"])
        results.append(HumanMessage(content=str(obs), name=tool_name))
    return {"messages": results}

def router(state: AgentState):
    """逻辑路由：判断是继续执行工具还是结束任务"""
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "execute_tools"
    if "RUNNING" in last_message.content or "已修复" in last_message.content:
        return END
    return "diagnose"

# 4. 构建工作流图
workflow = StateGraph(AgentState)

workflow.add_node("diagnose", diagnosis_node)
workflow.add_node("execute_tools", tool_node)

workflow.set_entry_point("diagnose")
workflow.add_conditional_edges(
    "diagnose",
    router,
    {
        "execute_tools": "execute_tools",
        "diagnose": "diagnose",
        END: END
    }
)
workflow.add_edge("execute_tools", "diagnose")

app = workflow.compile()

# 5. 测试运行
if __name__ == "__main__":
    # 请确保设置了 OPENAI_API_KEY
    inputs = {"messages": [HumanMessage(content="支付服务（payment-service）目前告警，请帮我诊断并尝试修复。")]}
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"\n--- Node: {key} ---")
            print(value["messages"][-1].content)