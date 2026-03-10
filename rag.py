from langchain_community.embeddings import ModelScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from operator import itemgetter
import os 

# 加载embedding模型，用于将query向量化
embeddings=ModelScopeEmbeddings(model_id='iic/nlp_corom_sentence-embedding_chinese-base') 

# 加载faiss向量库，用于知识召回
vector_db=FAISS.load_local('LLM.faiss',embeddings, allow_dangerous_deserialization=True)
retriever=vector_db.as_retriever(search_kwargs={"k":5})

# 用vllm部署openai兼容的服务端接口，然后走ChatOpenAI客户端调用
os.environ['VLLM_USE_MODELSCOPE']='True'
chat=ChatOpenAI(
    model="qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
    api_key="EMPTY",
    base_url='http://localhost:8000/v1'
)

# Prompt模板
system_prompt=SystemMessagePromptTemplate.from_template('You are a helpful assistant.')
user_prompt=HumanMessagePromptTemplate.from_template('''
Answer the question based only on the following context:

{context}

Question: {query}
''')
full_chat_prompt=ChatPromptTemplate.from_messages([system_prompt,MessagesPlaceholder(variable_name="chat_history"),user_prompt])

# 格式化检索到的文档为字符串
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Chat chain
chat_chain = {
    "context": itemgetter("query") | retriever | format_docs,
    "query": itemgetter("query"),
    "chat_history": itemgetter("chat_history"),
} | full_chat_prompt | chat

# 使用 RunnableWithMessageHistory 包装链，自动处理历史记录的读取与写入
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    chat_chain,
    get_session_history,
    input_messages_key="query",
    history_messages_key="chat_history",
)

# 开始对话
session_id = "user_session_1"
print(f"开始对话 (Session: {session_id})")

while True:
    query = input('query: ')
    if query.strip().lower() in ['exit', 'quit']:
        break
        
    response = conversational_rag_chain.invoke(
        {"query": query},
        config={"configurable": {"session_id": session_id}}
    )
    print(response.content)