from langchain_core.prompts import ChatPromptTemplate

RouterPrompt = ChatPromptTemplate.from_messages([
    ('system', 'you are a query classifier, answer in just one word'),
    ('human', 'the intel chips are one of the most used computer chips in the world'),
    ('ai', 'Technical'),
    ('human', 'Apple now owns 3 trillion dollar which makes it richer than countries like India, japan'),
    ('ai', 'Business'),
    ('human', 'President Trump went to India to meet Prime minister Modi.'),
    ('ai', 'Political'),
    ('human', '{article} give the answer in the following format {format_instructions}')
])

prompt1 = ChatPromptTemplate.from_messages([
    ('system', 'You are a information extractor'),
    ('human', '''Extract the information from the article and answer it in the following format
    format: {format_instructions}
    article: {article}''') 
])

prompt2 = ChatPromptTemplate.from_messages([
    ('system', 'you are a sentiment analyser'),
    ('human', '''analyse the article and infer the sentiments in it based on the article information and format the answer in the following format
    
    format: {format_instructions}
    article: {article}
    article_info : {article_info}''')
])

prompt3 = ChatPromptTemplate.from_messages([
    ('system', 'you are a article summary generator'),
    ('human', '''generate a short executive summary based on the article information and sentiments
     
     {article_info}
     {article_sentiment}''')
])




