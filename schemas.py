from pydantic import BaseModel, Field


class ArticleInfo(BaseModel):
    headline : str = Field(
        description = 'Headline of the news article'
    )
    topic : str = Field(
        description = 'Topic of the article'
    )
    key_people : list[str] = Field(
        description = 'List of key people mentioned in the article'
    )
    key_facts : list[str] = Field(
        description = 'Key facts mentioned in the article with numbers'
    )
    source_credibility : str = Field(
        description = 'The credibility of the source of the article'
    )
    article_type : str = Field(
        description = 'Type of the article'
    )

class ArticleSentiment(BaseModel):
    sentiment : str = Field(
        description = 'Sentiment of the article'
    )
    bias_score : int = Field(
        description = 'Give a bias on a scale of 0 to 10'
    )
    bias_indicators : list[str] = Field(
        description = 'list all the indicators of biasness separated by newline'
    )
    tone : str = Field(
        description = 'Tone of the article'
    )
    objectivity_rating : int = Field(
        description = 'Give a objectivity rating on a scale of 1-10'
    )

class RouteDecision(BaseModel):
    category : str = Field(
        description = 'Category of the article'
    )
    reasoning :str =Field(
        description = 'Give a one sentence reason for choosing the category'
    )
