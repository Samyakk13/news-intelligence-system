import os, json
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_groq import ChatGroq
from articles import tech_article, business_article, politics_article
from prompts import prompt1, prompt2, prompt3, RouterPrompt
from schemas import RouteDecision, ArticleInfo, ArticleSentiment
from pydantic import BaseModel, Field
from chains import build_chain1, chain2, chain3, router_chain
from RAG import ask

system_messages = {
    "Technical": 'you are a technical journalist with expertise in softwares, AI and technical industry. Extract the information from the article with a focus on technical details',
    "Business": 'you are a business journalist with expertise on finance, business, market evaluation. Extract the information from the article with a focus on business and market details',
    "Political": 'you are a politics journalist with expertise on politics, government policies and current affairs. Extract the information from the article with a focus on political details'
}

def run_pipeline(article):
    route = router_chain.invoke({'article': article})
    # print(f"The category of the article is {route['category']}\n")
    # print(f"The reason for choosing the category is {route['reasoning']}\n")

    if route['category'] == "Technical":
        system_message = system_messages["Technical"]
    elif route['category'] == "Business":
        system_message = system_messages["Business"]
    elif route['category'] == "Political":
       system_message = system_messages["Political"] 
    

    chain1 = build_chain1(system_message)
    article_info = chain1.invoke({'article': article})
    article_sentiment = chain2.invoke({
        'article': article,
        'article_info': json.dumps(article_info)
    })
    summary = chain3.invoke({
        'article_info': json.dumps(article_info),
        'article_sentiment': json.dumps(article_sentiment)
    })
    print("="*50)
    print("INTELLIGENCE REPORT OF ARTICLE")
    print("="*50)
    print(f"Category : {route['category']}\n")
    print(f"Headline : {article_info['headline']}\n")
    print(f"Topic : {article_info['topic']}\n")
    print(f"Type : {article_info['article_type']}\n")
    print("\n")
    print(f"Key People : {article_info['key_people']}\n")
    print(f"Key Facts : {article_info['key_facts']}\n")
    print("\n")
    print(f"Sentiment : {article_sentiment['sentiment']} | Bias Score : {article_sentiment['bias_score']}\n")
    print(f"Tone : {article_sentiment['tone']}\n")
    print(f"Bias Indicators : {article_sentiment['bias_indicators']}\n")
    print("\n")
    print("="*50)
    print("Executive Briefing")
    print("="*50)
    print(summary)


run_pipeline(tech_article)
ask("What did TechVision announce?")
ask("Who made the announcement?")                 
ask("What did he say about job losses?")                  
ask("How much funding did the company behind that raise?") 
ask("Summarise everything we discussed so far")            






    



