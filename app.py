from dotenv import load_dotenv
import os       
load_dotenv()


from langchain_core.messages import HumanMessage , SystemMessage
from langchain_groq import ChatGroq
from langchain_community.tools import tool , DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain import tools
import math

search = DuckDuckGoSearchRun()

llm = ChatGroq(model=os.getenv("groq_model") , api_key=os.getenv("groq_API_KEY"))

@tool
def web_search(query: str) -> str:
    """"
    use this tool for any question about real-world facts, documentation,
    'latest' information, or current ddetails about technologies like LangChain.
    always prefer this tool when the user is asking to tell' , 'explain', 'find',
    or 'list' inforamtion about a topic.
    """
    return search.run(query)

@tool
def simple_calculator(expression: str) -> str:
    """
    Evaluate a math expression safetly.
    use this for numeric calculations, e.g. '2 + 3 * 4' or 'math.sqrt(16)'.
    """
    try:
        result = eval(expression , {"math": math})
        return f"Result : {result}"
    
    except Exception as e:
        return f"Error evaluating expression: {e}"
    
tools = [web_search , simple_calculator]

system_prompt = SystemMessage(content=("You are an AI Study Assistant."
                              "you can search the web amnd do calculations when helpful."
                              " Always explains your reasoning in simple language.")  
)

agent = create_agent(model=llm , tools=tools , system_prompt=system_prompt.content,
                     )


while True:
    input_query = input("you:")
    result = agent.invoke({
        "messages":[HumanMessage(content=input_query)]})
    
    messages = result.get("messages" , [])
    final_msg = messages[-1] if messages else result
    print(final_msg.content if hasattr(final_msg , "content") else final_msg)
    
##res = llm.invoke([HumanMessage(content="give me description about java programming language")])

##print(res.content)





