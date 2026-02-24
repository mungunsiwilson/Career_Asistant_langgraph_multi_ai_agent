from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools import DuckDuckGoSearchResults #searching tools
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import sys
from langchain_tavily import TavilySearch
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os



load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

class JobSearch:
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

    def find_jobs(self, user_input, max_results=5):
        """Search and find jobs with enhanced filtering and saving options."""
        from langchain_core.prompts import ChatPromptTemplate
        from datetime import datetime
        import json
        
        print("\n" + "="*70)
        print("JOB SEARCH ASSISTANT")
        print("="*70)
        print(f"Query: {user_input}")
        print(f"Max Results: {max_results}")
        print("-"*70)
        
        try:
            # Step 1: Invoke search tool
            print("🔎 Searching job listings...")
            results = self.tools[0].invoke(f"{user_input} job vacancies {datetime.now().year}")
            
            # Step 2: Create prompt for job parsing
            parse_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are a job search expert. Extract and analyze job listings from the search results.

    INSTRUCTIONS:
    1. Find the {max_results} most relevant job postings
    2. For each job, extract:
    - Job Title
    - Company Name
    - Location (city, country, remote)
    - Job Type (Full-time/Part-time/Contract)
    - Experience Level (Entry/Mid/Senior)
    - Brief Description (1-2 sentences)
    - Key Requirements (3-5 bullet points)
    - Application Link/URL (if available)
    - Salary Range (if mentioned)
    - Posted Date (if available)

    3. Format each job clearly with separators
    4. Include a relevance score (1-10) for each job
    5. If no exact matches, suggest 3 alternative search terms

    OUTPUT FORMAT:
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    🎯 JOB number: [Job Title]
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    🏢 Company: [Company Name]
    📍 Location: [Location]
    💼 Type: [Job Type]
    📈 Level: [Experience Level]
    📅 Posted: [Date]
    💰 Salary: [Range if available]
    ⭐ Relevance: [Score]/10

    📝 DESCRIPTION:
    [Brief description]

    ✅ REQUIREMENTS:
    • [Requirement 1]
    • [Requirement 2]
    • [Requirement 3]

    🔗 APPLY: [Link]
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """),
                ("human", "Search results: {results}")
            ])
            
            # Step 3: Process results
            print("Processing job listings...")
            parse_chain = parse_prompt | self.model
            formatted_jobs = parse_chain.invoke({"results": results}).content
            
            # Step 4: Display results
            print("\n" + "="*70)
            print("JOB SEARCH RESULTS")
            print("="*70 + "\n")
            print(formatted_jobs)
            
            # Step 5: Save results to file
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"job_search_{timestamp}.txt"
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("="*70 + "\n")
                f.write("JOB SEARCH RESULTS\n")
                f.write(f"Query: {user_input}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*70 + "\n\n")
                f.write(formatted_jobs)
            
            print("\n" + "="*70)
            print(f"Results saved to: {filename}")
            print("="*70)
            
            # Step 6: Extract alternative searches if no jobs found
            if "no jobs" in formatted_jobs.lower() or "not found" in formatted_jobs.lower():
                print("\nNo exact matches found. Try these alternatives:")
                
                alt_prompt = ChatPromptTemplate.from_messages([
                    ("system", "Based on the user's search query, suggest 3 alternative job search terms. Return ONLY the terms, one per line."),
                    ("human", f"Original search: {user_input}")
                ])
                
                alt_chain = alt_prompt | self.model
                alternatives = alt_chain.invoke({}).content
                print(alternatives)
            
            return formatted_jobs
            
        except Exception as e:
            print(f"\nError searching for jobs: {e}")
            return f"Error: {e}"


if __name__ == "__main__":
    # Create an instance of LearningResourceAgent
    agent = JobSearch()
    
    # Now call QueryBot as a method on the instance
    #input_text = "What is langgraph"
    agent.find_jobs("Can you please find latest jobs, i am an accountant")
    