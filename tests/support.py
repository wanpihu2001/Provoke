from langchain_core.messages import AIMessage
def ai(name,args):
    return AIMessage(content='',tool_calls=[dict(id='offline_'+name,name=name,args=args)])
