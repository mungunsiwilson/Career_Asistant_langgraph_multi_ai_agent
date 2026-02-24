# Creating Learning class (Tutorial anf Q&A sessions)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools import DuckDuckGoSearchResults #searching tools
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import sys
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os


from helper import trim_conversation

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

class LearningResourceAgent:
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
    
    def TutorialAgent(self, user_input):
        """Simpler tutorial creation without complex agent setup."""
        
        # Direct prompt for tutorial creation
        messages = [
            SystemMessage(content="""You are an expert tutorial creator. 
            Create detailed, step-by-step tutorials on any topic.
            Include examples, code snippets, and practical advice."""),
            HumanMessage(content=f"Create a tutorial about: {user_input}")
        ]
        
        prompt = ChatPromptTemplate.from_messages(messages)
        prompt = prompt.format_messages()
        response = self.model.invoke(prompt)
        
        return response.content

    def QueryBot(self, user_input):
        # LangGraph node for interactive Q&A. Expects state with 'query' key.
        # Initiates a Q&A loop for continuous interaction with the user
        print("\nStarting the Q&A session. Type 'exit' to end the session.\n")

        # Initialize from the state's initial query
        conversation_history = [HumanMessage(content=user_input)]
        record_QA_session = [f'User Query: {user_input}\n']

        # Get model from state 
        model = self.model

        while True:
            # Trim conversation history to maintain prompt size
            conversation_history = trim_conversation(conversation_history)
            
            messages = [SystemMessage(content= "You are an expert educational assistant, Your job is to give short and direct answers to students questions with an example if possible for better understanding.")]
            
            messages.extend(conversation_history)

            # Generate a response from the AI model and update conversation history
            prompt = ChatPromptTemplate.from_messages(messages)
            response = model.invoke(prompt.invoke({}))
            record_QA_session.append(f'\nExpert Response: {response.content}\n')
            
            conversation_history.append(AIMessage(content=response.content))
            
            # Display the AI's response and prompt for user input
            print('*' * 50 + 'AGENT' + '*' * 50)
            print("\nEXPERT AGENT RESPONSE:", response.content)
            
            print('*' * 50 + 'USER' + '*' * 50)

            try:
                user_input = input("\nYOUR QUERY: ")
            except (EOFError, KeyboardInterrupt):
                print("\n\nSession terminated.")
                user_input = "exit"
            
            # Exit the Q&A loop if the user types 'exit'
            if user_input.lower().strip() == "exit":
                print("Ending the chat session.")
                break

            # Record and update
            record_QA_session.append(f'\nUser Query: {user_input}\n')
            conversation_history.append(HumanMessage(content=user_input))

if __name__ == "__main__":
    # Create an instance of LearningResourceAgent
    agent = LearningResourceAgent()
    
    # Now call QueryBot as a method on the instance
    input_text = "What is langgraph"
    result = agent.TutorialAgent(input_text)
    print(result)
    
