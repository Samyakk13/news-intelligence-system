from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_groq import ChatGroq
import os, json
from secret_key import groq_key
from prompts import RouterPrompt, prompt1, prompt2, prompt3
from schemas import ArticleInfo, ArticleSentiment, RouteDecision
from pydantic import BaseModel, Field
from articles import tech_article, business_article, politics_article

os.environ["GROQ_API_KEY"] = groq_key

chat = ChatGroq(
    model = 'llama-3.3-70b-versatile', 
    temperature = 0.0
)

test_article = """
TechVision Inc, a London-based software company, unveiled its new 
artificial intelligence platform called VisionAI on Monday. Chief 
Executive Officer Mark Thompson announced the product at a press 
conference in central London, claiming it can automate up to 70 percent 
of routine business tasks. The platform uses a combination of computer 
vision and natural language processing to analyse documents, emails, 
and spreadsheets without human intervention. VisionAI has already been 
adopted by 50 companies during its beta testing phase, including three 
FTSE 100 firms whose names have not been disclosed. The company raised 
120 million pounds in Series B funding last week led by venture capital 
firm Apex Partners, bringing its total valuation to 800 million pounds. 
Critics have raised concerns about job losses, with trade union Unite 
estimating that widespread adoption of such tools could displace up to 
50,000 administrative workers in the UK over the next five years. 
Thompson dismissed these concerns, arguing that VisionAI would create 
more jobs than it replaces by enabling companies to grow faster. 
TechVision plans to launch VisionAI publicly in March 2026 with pricing 
starting at 500 pounds per month for small businesses.
"""

RouterParser = JsonOutputParser(pydantic_object=RouteDecision)
router_prompt = RouterPrompt.partial(format_instructions = RouterParser.get_format_instructions())
router_chain = router_prompt | chat | RouterParser

def build_chain1(system_message=None):
    chain1_parser = JsonOutputParser(pydantic_object=ArticleInfo)
    
    if system_message:
        # router is active — build prompt with custom system message
        p = ChatPromptTemplate.from_messages([
            ("system", system_message ),
            ("human", "{article}, {format_instructions}")
        ])
    else:
        # no router — use default prompt1 from prompts.py
        p = prompt1
    
    p = p.partial(format_instructions=chain1_parser.get_format_instructions())
    return p | chat | chain1_parser


# article_info = chain1.invoke({'article': test_article})
# print(f"Article headline: {article_info['headline']}")

chain2_parser = JsonOutputParser(pydantic_object=ArticleSentiment)
chain2_prompt = prompt2.partial(format_instructions = chain2_parser.get_format_instructions )
chain2 = chain2_prompt | chat | chain2_parser

# article_sentiment = chain2.invoke({'article': test_article,
#                                    'article_info': json.dumps(article_info)})


chain3 = prompt3 | chat | StrOutputParser()
# summary = chain3.invoke({
#     'article_info' : json.dumps(article_info),
#     'article_sentiment': json.dumps(article_sentiment)
# })


