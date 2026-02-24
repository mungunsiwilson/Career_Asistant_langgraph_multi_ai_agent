# Importing message types and utilities from langchain_core:
# AIMessage, HumanMessage, SystemMessage: Define different types of messages in a conversation.
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

model = init_chat_model(model="deepseek/deepseek-r1-0528:free",
                        model_provider="openai",
                        base_url="https://openrouter.ai/api/v1",
                        api_key= api_key
                        )

# trim_messages: Utility to manage and limit the number of messages in a conversation history.
def trim_conversation(prompt):
    """Trims conversation history to retain only the latest messages within the limit."""
    max_messages = 10  # Limit the conversation history to the latest 10 messages
    return trim_messages(
        prompt,
        max_tokens=max_messages,  # Specifies the maximum number of messages allowed
        strategy="last",  # Trimming strategy to keep the last messages
        token_counter=len,  # Counts tokens/messages using the length of the list
        start_on="human",  # Start trimming when reaching the first human message
        include_system=True,  # Include system messages in the trimmed history
        allow_partial=False,  # Ensures only whole messages are included
    )

def summarize_cv(cv_text):
    
    
    # Truncate CV if it's extremely long (keep first 8000 chars for LLM)
    if len(cv_text) > 8000:
        cv_text = cv_text[:8000] + "\n...[truncated]"
    
    prompt = f"""You are an expert CV/resume analyzer. Your task is to create a CONCISE, KEYWORD-RICH summary of this CV.

    RULES:
    1. Extract ONLY the most important information - skills, experience, achievements, education
    2. Use bullet points or short phrases, NOT long sentences
    3. Include SPECIFIC technologies, tools, and methodologies mentioned
    4. Include quantifiable achievements (%, $, years, team size)
    5. Focus on RELEVANCE, not everything in the CV
    6. Keep it to 2 paragraphs maximum
    7. Use the actual keywords from the CV, don't invent skills
    8. Format as clean, scannable text


    CV TEXT:
    ---
    {cv_text}
    ---

    YOUR CONCISE CV SUMMARY:
    """
    
    try:
        messages = [
            SystemMessage(content="""You are a precise CV summarizer. You extract only the most relevant 
            keywords, skills, and achievements. You NEVER invent information. You format output as clean, 
            scannable paragraphs with bullet points for key achievements."""),
            HumanMessage(content=prompt)
        ]
        
        response = model.invoke(messages)
        summary = response.content.strip()
        
        # Clean up the summary
        summary = summary.replace("```", "").replace("markdown", "").strip()
        
        
        return summary
        
    except Exception as e:
        print(f"Error summarizing CV: {e}")
        
        # Fallback: simple keyword extraction
        return ""


def summarize_jd(jd_text):

    # Truncate JD if it's extremely long (keep first 8000 chars for LLM)
    if len(jd_text) > 8000:
        jd_text = jd_text[:8000] + "\n...[truncated]"
    
    prompt = f"""You are an expert job description analyzer. Your task is to create a CONCISE, KEYWORD-RICH summary of this Job Description.

    RULES:
    1. Extract ONLY the most important information - MUST-HAVE skills, years of experience, education requirements, and key responsibilities
    2. Use bullet points or short phrases, NOT long sentences
    3. Include SPECIFIC technologies, tools, platforms, and methodologies mentioned
    4. Separate MUST-HAVE requirements from NICE-TO-HAVE preferences
    5. Include quantifiable requirements (years of experience, team size, budget, scope)
    6. Keep it to 2 paragraphs maximum
    7. Use the actual keywords from the job description, don't invent requirements
    8. Format as clean, scannable text with clear sections

    JD TEXT:
    ---
    {jd_text}
    ---

    YOUR CONCISE JD SUMMARY:
    """
    
    try:
        messages = [
            SystemMessage(content="""You are a precise Job Description analyzer. You extract only the most essential 
            requirements, skills, and responsibilities. You NEVER invent information. You format output as clean, 
            scannable bullet points with clear sections for must-have skills, nice-to-have skills, and key responsibilities."""),
            HumanMessage(content=prompt)
        ]
        
        response = model.invoke(messages)
        summary = response.content.strip()
        
        # Clean up the summary
        summary = summary.replace("```", "").replace("markdown", "").strip()
        
        
        return summary
        
    except Exception as e:
        print(f"Error summarizing CV: {e}")
        
        # Fallback: simple keyword extraction
        return ""

if __name__ == "__main__":
    
    # Now call QueryBot as a method on the instance
    with open(r'C:\\Users\\Mungunsi\\Desktop\\Projects\\Career_Asistant_langgraph_multi_ai_agent\\cv.txt', 'r', encoding='utf-8') as file:
        input_text = file.read()
    result = summarize_cv(input_text)
    print(result)
    