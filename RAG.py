from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chains import build_chain1, chain2, chain3
import json, os, shutil
from langchain_core.documents import Document
from articles import *
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from chains import chat
from langchain_core.output_parsers import StrOutputParser

if os.path.exists("./news_intelligence"):
    shutil.rmtree("./news_intelligence")

embeddings = HuggingFaceEmbeddings(model_name = 'all-MiniLM-L6-v2')
raw_docs = [
Document(page_content=tech_article,     metadata={"source": "tech"}),
Document(page_content=business_article, metadata={"source": "business"}),
Document(page_content=politics_article, metadata={"source": "politics"})
]
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = splitter.split_documents(raw_docs)
print(f"total number of chunks : {len(chunks)}")
print(f"Chunk metadata : {chunks[0].metadata}")
print(f"sample chunk : {chunks[0].page_content[:200]}")

vector_store = Chroma.from_documents(
    chunks, 
    embedding = embeddings,
    persist_directory = './news_intelligence'
)

retriever = vector_store.as_retriever(
    search_type = 'similarity',
    search_kwargs = {'k': 3}
)

def format_docs(chunks):
    return "\n\n".join(doc.page_content for doc in chunks)


conv_prompt = ChatPromptTemplate.from_messages([
    ('system', 'answer, if the question in the context, if the question is out of context answer I dont know context: {context}'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{question}')
])
chat_history = []

def ask(question):
    rag_chain = (
        {
            "context"     : retriever | format_docs,
            "question"       : RunnablePassthrough(),
            "chat_history": lambda _: chat_history
        }
        | conv_prompt
        | chat
        | StrOutputParser()
    )

    response = rag_chain.invoke(question)

    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))

    print(f"\nYou: {question}")
    print(f"AI:  {response}")
    print(f"[Memory: {len(chat_history)} messages]\n")

