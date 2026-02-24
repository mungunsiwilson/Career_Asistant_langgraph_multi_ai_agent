from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools import DuckDuckGoSearchResults #searching tools
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import sys
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
from datetime import datetime


from helper import summarize_cv, summarize_jd

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

# Lets create a class for Resume making
class ResumeMaker:
    def __init__(self):
        # Initialize the chat model, prompt template, and search tools
        self.model = init_chat_model(model="deepseek/deepseek-r1-0528:free",
                                    model_provider="openai",
                                    base_url="https://openrouter.ai/api/v1",
                                    api_key= api_key
                                    )
        #self.prompt = prompt
        self.conversation_history = []
        self.tools = [DuckDuckGoSearchResults()]

    def Create_Resume(self):
        """Generate a tailored CV based on country, job description, and existing CV."""
        
        print("\n" + "="*70)
        print("TAILORED CV GENERATOR")
        print("="*70)
        print("This tool will create a customized CV tailored to a specific")
        print("job and country format based on your existing CV.")
        print("="*70)
        
        # ============= STEP 1: COLLECT INPUTS =============
        print("\n" + "-"*70)
        print("STEP 1: TARGET COUNTRY")
        print("-"*70)
        print("Which country's CV format do you need? (e.g., USA, UK, Canada, Germany, Australia, etc.)")
        country = input("> ").strip()
        if country.lower() == "exit": return
        if not country:
            print("Country is required. Exiting.")
            return
        
        # ============= STEP 2: JOB DESCRIPTION =============
        print("\n" + "-"*70)
        print(f"STEP 2: JOB DESCRIPTION")
        print("-"*70)
        print("Paste the job description below (Press Enter twice when done):")
        
        jd_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit": return
            if line.strip() == "" and len(jd_lines) > 0:
                break
            if line.strip():
                jd_lines.append(line)
        
        job_description = "\n".join(jd_lines)
        
        if not job_description.strip():
            print("No job description provided. Exiting.")
            return
        
        job_description = summarize_jd(job_description)
        
        # ============= STEP 3: USER'S CV =============
        print("\n" + "-"*70)
        print(f"STEP 3: YOUR CURRENT CV")
        print("-"*70)
        print("Paste your existing CV below (Press Enter twice when done):")
        
        cv_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit": return
            if line.strip() == "" and len(cv_lines) > 0:
                break
            if line.strip():
                cv_lines.append(line)
        
        user_cv = "\n".join(cv_lines)
        
        if not user_cv.strip():
            print("No CV provided. Exiting.")
            return
        
        user_cv = summarize_cv(user_cv)
        # ============= STEP 4: GENERATE TAILORED CV =============
        print("\n" + "="*70)
        print(f"GENERATING TAILORED CV FOR {country.upper()}...")
        print("="*70)
        
        prompt = f"""You are an expert CV writer specializing in {country} job applications.

    TASK: Create a tailored CV for this specific job by adapting the candidate's existing CV.

    JOB DESCRIPTION:
    {job_description}

    CANDIDATE'S CURRENT CV:
    {user_cv}

    REQUIREMENTS:
    1. Tailor the CV to match THIS SPECIFIC job description
    2. Highlight the most relevant experience and skills for this role
    3. Rewrite bullet points using strong action verbs
    4. Quantify achievements with numbers where possible
    5. Use reverse chronological order
    6. Follow standard professional CV format for {country}
    7. Keep all information truthful - never invent experience
    8. Remove irrelevant information that doesn't support this application
    9. Include relevant keywords from the job description
    10. 1-2 pages maximum

    OUTPUT:
    Generate the complete, tailored CV in plain text format.
    Start with a strong professional summary tailored to this specific role.
    Use clear section headings.
    """
        
        try:
            messages = [
                SystemMessage(content=f"You are a professional CV writer specializing in {country} job applications. You create tailored, ATS-friendly CVs that highlight relevant experience."),
                HumanMessage(content=prompt)
            ]
            
            response = self.model.invoke(messages)
            tailored_cv = response.content
            
            # ============= STEP 5: DISPLAY TAILORED CV =============
            print("\n" + "="*70)
            print(f"TAILORED CV FOR {country.upper()} POSITION")
            print("="*70 + "\n")
            print(tailored_cv)
            
            # ============= STEP 6: SAVE TO FILE =============
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"tailored_cv_{country}_{timestamp}.txt"
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(tailored_cv)
            
            print("\n" + "="*70)
            print(f"Tailored CV saved to: {filename}")
            print("="*70)
            
            return tailored_cv
            
        except Exception as e:
            print(f"\nError generating tailored CV: {e}")
            return None
        
if __name__ == "__main__":
    # Create an instance of LearningResourceAgent
    agent = ResumeMaker()
    
    # Now call QueryBot as a method on the instance
    #input_text = "What is langgraph"
    agent.Create_Resume()
    
