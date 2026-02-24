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
import json
import re
import random


from helper import trim_conversation, summarize_cv, summarize_jd

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")


# Creatr Interview Handling (Interview Question Prep and MockInterview)
class InterviewAgent:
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

    def Interview_questions(self):
        """Generate personalized interview questions and allow follow-up discussion."""
        
        print("\n" + "="*70)
        print("PERSONALIZED INTERVIEW QUESTION GENERATOR")
        print("="*70)
        print("This tool analyzes a job description and your CV to generate")
        print("customized interview questions and ideal answers.")
        print("="*70)
        
        # ============= STEP 1: GET JOB DESCRIPTION =============
        print("\nSTEP 1: Paste the JOB DESCRIPTION below")
        print("   (Press Enter twice when done, or type 'exit' to quit)")
        print("-"*70)
        
        jd_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit":
                print("Exiting Interview Question System. Goodbye!")
                return
            if line.strip() == "":
                break
            jd_lines.append(line)
        
        raw_jd = "\n".join(jd_lines)
        
        if not raw_jd.strip():
            print("No job description provided. Exiting.")
            return
        
        # ============= STEP 2: GET CV/RESUME =============
        print("\nSTEP 2: Paste your CV/RESUME below")
        print("   (Press Enter twice when done, or type 'exit' to quit)")
        print("-"*70)
        
        cv_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit":
                print("Exiting Interview Question System. Goodbye!")
                return
            if line.strip() == "":
                break
            cv_lines.append(line)
        
        raw_cv = "\n".join(cv_lines)
        
        if not raw_cv.strip():
            print("No CV provided. Exiting.")
            return
        
        print("\nJob description and CV received. Analyzing documents...\n")
        
        # ============= STEP 3: SUMMARIZE DOCUMENTS USING LLM =============
        print("="*70)
        print("PHASE 1: AI DOCUMENT SUMMARIZATION")
        print("="*70)
        
        # Summarize Job Description
        jd_summary = summarize_jd(raw_jd)
        print("\nJOB DESCRIPTION SUMMARY:")
        print("-"*50)
        print(jd_summary)
        
        # Summarize CV
        cv_summary = summarize_cv(raw_cv)
        print("\nCV SUMMARY:")
        print("-"*50)
        print(cv_summary)
        
        # ============= STEP 4: GENERATE PERSONALIZED QUESTIONS =============
        print("\n" + "="*70)
        print("PHASE 2: PERSONALIZED QUESTION GENERATION")
        print("="*70)
        
        prompt = f"""You are an expert technical interviewer and HR specialist conducting a job interview.

    Your task is to analyze the CANDIDATE'S CV SUMMARY against the JOB DESCRIPTION SUMMARY and generate 7-12 personalized interview questions with ideal answers.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    JOB DESCRIPTION SUMMARY:
    {jd_summary}
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    CANDIDATE'S CV SUMMARY:
    {cv_summary}
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    INSTRUCTIONS:
    1. Analyze the gap between what the job requires and what the candidate has
    2. Create questions that test the candidate on their potential weaknesses
    3. Create questions that allow the candidate to showcase their strengths
    4. Include these question types:
    - Questions about missing skills/experience gaps (2-3 questions)
    - Questions to verify claimed expertise (2-3 questions)  
    - Behavioral questions based on CV experiences (2-3 questions)
    - Role-specific scenario questions (2-3 questions)
    - Cultural fit/motivation questions (1-2 questions)

    5. For EACH question, provide:
    - WHY this question is being asked (what you're evaluating)
    - The IDEAL ANSWER with specific points to look for
    - Follow-up prompts to dig deeper

    FORMAT YOUR RESPONSE EXACTLY LIKE THIS:

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    INTERVIEW QUESTIONS FOR [JOB TITLE - extract from JD summary]

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    QUESTION 1: [Question]

    WHAT WE'RE LOOKING FOR:
    [Explain what skills/competencies this question evaluates]

    IDEAL ANSWER:
    [Detailed ideal answer with key points the candidate should mention]

    FOLLOW-UP:
    [Suggested follow-up questions to probe deeper]

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    [Continue for all questions...]

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SUMMARY:
    - Total Questions: [number]
    - Candidate's Strengths: [2-3 bullet points]
    - Areas to Probe Further: [2-3 bullet points]
    - Overall Assessment Focus: [brief recommendation]
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """
        
        try:
            messages = [
                SystemMessage(content="""You are an expert interviewer who creates personalized, 
                insightful interview questions based on actual CV vs job description gaps. 
                Your questions are practical, fair, and designed to identify the best candidate."""),
                HumanMessage(content=prompt)
            ]
            
            response = self.model.invoke(messages)
            questions_answers = response.content
            
            # ============= STEP 5: DISPLAY RESULTS =============
            print("\n" + "="*70)
            print("PERSONALIZED INTERVIEW QUESTIONS GENERATED")
            print("="*70 + "\n")
            print(questions_answers)
            
            # ============= STEP 6: DISCUSSION & CLARIFICATION SECTION =============
            print("\n" + "="*70)
            print("PHASE 3: DISCUSSION & CLARIFICATION")
            print("="*70)
            print("\nYou can now ask follow-up questions about the interview questions above or type 'exit' to end the session.")
            print("-"*70)
            
            # Discussion loop - ENDS COMPLETELY on 'exit'
            while True:
                try:
                    user_followup = input("\nYour question: ")
                    
                    if user_followup.lower().strip() == "exit":
                        print("\nThank you for using the Personalized Interview Question Generator. Goodbye!")
                        return questions_answers  # COMPLETE EXIT - NO RETURN TO MENU
                    
                    # Create discussion prompt with context
                    discussion_prompt = f"""You are an expert interview coach. You already generated these interview questions and answers for a candidate:

    {questions_answers}

    The candidate now asks: "{user_followup}"

    Provide a clear, helpful, and detailed explanation to help them understand better.
    Be supportive and educational in your response.
    """
                    
                    discussion_messages = [
                        SystemMessage(content="""You are an expert interview coach and career advisor. 
                        You help candidates understand interview questions, what interviewers are looking for,
                        and how to prepare effective answers. You are patient, detailed, and encouraging."""),
                        HumanMessage(content=discussion_prompt)
                    ]
                    
                    discussion_response = self.model.invoke(discussion_messages)
                    print(f"\nCOACH: {discussion_response.content}")
                    print("-"*70)
                    
                except (EOFError, KeyboardInterrupt):
                    print("\n\nSession terminated. Goodbye!")
                    return questions_answers  # COMPLETE EXIT
            
        except Exception as e:
            print(f"\nError generating questions: {e}")
            print("Please try again.")
            return None
    
    def Mock_Interview(self):
        """Simulate a real interview with grading and feedback."""
        print("\n" + "="*70)
        print("AI-POWERED MOCK INTERVIEW SIMULATOR")
        print("="*70)
        print("This tool will conduct a realistic job interview based on")
        print("your CV and the job description you provide.")
        print("="*70)
        
        # ============= STEP 1: GET JOB DESCRIPTION =============
        print("\nSTEP 1: Paste the JOB DESCRIPTION below")
        print("   (Press Enter twice when done, or type 'exit' to quit)")
        print("-"*70)
        
        jd_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit":
                print("Exiting Mock Interview. Goodbye!")
                return
            if line.strip() == "":
                break
            jd_lines.append(line)
        
        job_description = "\n".join(jd_lines)
        
        if not job_description.strip():
            print("No job description provided. Exiting.")
            return
        
        # ============= STEP 2: GET CV/RESUME =============
        print("\nSTEP 2: Paste your CV/RESUME below")
        print("   (Press Enter twice when done, or type 'exit' to quit)")
        print("-"*70)
        
        cv_lines = []
        while True:
            line = input()
            if line.strip().lower() == "exit":
                print("Exiting Mock Interview. Goodbye!")
                return
            if line.strip() == "":
                break
            cv_lines.append(line)
        
        cv = "\n".join(cv_lines)
        
        if not cv.strip():
            print("No CV provided. Exiting.")
            return
        
        # ============= STEP 3: SUMMARIZE DOCUMENTS =============
        print("\nDocuments received. Analyzing your profile...\n")
        print("="*70)
        print("ANALYZING JOB DESCRIPTION & CV")
        print("="*70)
        
        jd_summary = summarize_jd(job_description)
        cv_summary = summarize_cv(cv)
        
        
        # ============= STEP 4: INITIALIZE INTERVIEW =============
        print("\n" + "="*70)
        print("STARTING MOCK INTERVIEW")
        print("="*70)
        print("\nInterviewer will now begin the session, type 'exit' at any time to end the interview.")
        print("-"*70)
        
        # Initialize conversation and tracking
        self.prompt = []
        interview_record = []
        question_count = 0
        MAX_QUESTIONS = random.randint(7, 10)
        print(f"\nInterview length: {MAX_QUESTIONS} questions\n")
        
        # Initialize JSON file for grading
        grades_file = "interview_grades.json"
        interview_data = {
            "candidate": cv_summary[:200],
            "job": jd_summary[:200],
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "questions": []
        }
        
        # Save initial empty grades file
        with open(grades_file, 'w') as f:
            json.dump(interview_data, f, indent=2)
        
        # ============= STEP 5: FIRST QUESTION - INTRODUCTION =============
        intro_prompt = f"""You are a professional interviewer conducting a job interview.

    JOB DESCRIPTION SUMMARY:
    {jd_summary}

    CANDIDATE CV SUMMARY:
    {cv_summary}

    This is the BEGINNING of the interview. Your FIRST task is to:
    1. Greet the candidate professionally
    2. Ask them to introduce themselves
    3. Make it feel natural and welcoming

    Keep your response concise (2-3 sentences).
    """
        
        intro_messages = [
            SystemMessage(content="You are a professional, friendly interviewer."),
            HumanMessage(content=intro_prompt)
        ]
        
        intro_response = self.model.invoke(intro_messages)
        first_question = intro_response.content
        
        # Add to conversation
        self.prompt.append(HumanMessage(content="I am ready for the interview."))
        interview_record.append('Candidate: I am ready for the interview.\n')
        
        print("\nINTERVIEWER (Q1):", first_question)
        interview_record.append(f'Interviewer: {first_question}\n')
        
        # Get candidate's introduction
        user_input = input("\nYOU: ")
        interview_record.append(f'Candidate: {user_input}\n')
        self.prompt.append(HumanMessage(content=user_input))
        
        # ============= GRADE INTRODUCTION ANSWER =============
        grading_prompt = f"""You are an expert interview evaluator. Grade this candidate's introduction.

    JOB REQUIREMENTS:
    {jd_summary}

    CANDIDATE CV:
    {cv_summary}

    INTERVIEW QUESTION (INTRODUCTION):
    {first_question}

    CANDIDATE'S ANSWER:
    {user_input}

    Provide a grade in this EXACT JSON format:
    {{
        "question": "{first_question}",
        "answer": "{user_input[:200]}...",
        "grade": "A/B/C/D/F",
        "score": 0-10,
        "strengths": ["strength1", "strength2"],
        "weaknesses": ["weakness1", "weakness2"],
        "feedback": "Brief constructive feedback",
        "suggested_improvement": "How to improve this answer"
    }}

    Be honest and constructive. Use ONLY this JSON format.
    """
        
        grading_messages = [
            SystemMessage(content="You are an expert interview evaluator. Grade honestly and constructively."),
            HumanMessage(content=grading_prompt)
        ]
        
        try:
            grade_response = self.model.invoke(grading_messages)
            
            json_match = re.search(r'\{.*\}', grade_response.content, re.DOTALL)
            if json_match:
                grade_data = json.loads(json_match.group())
                
                with open(grades_file, 'r') as f:
                    current_data = json.load(f)
                
                current_data["questions"].append(grade_data)
                
                with open(grades_file, 'w') as f:
                    json.dump(current_data, f, indent=2)
                
        except Exception as e:
            print(f"\n Could not grade introduction: {e}")
        
        question_count += 1
        
        # ============= STEP 6: MAIN INTERVIEW LOOP =============
        while question_count < MAX_QUESTIONS:
            # Trim conversation if needed
            self.prompt = trim_conversation(self.prompt)
            
            # Generate next interview question based on context
            question_prompt = f"""You are a professional interviewer. Continue the interview.

    JOB REQUIREMENTS:
    {jd_summary}

    CANDIDATE PROFILE:
    {cv_summary}

    INTERVIEW SO FAR:
    {self.format_conversation(self.prompt[-6:])}

    Your task:
    1. Ask a RELEVANT interview question based on the job requirements and the candidate's previous answers
    2. Question should be natural and conversational
    3. Vary question types (technical, behavioral, situational)
    4. This is question #{question_count + 1} of {MAX_QUESTIONS}

    Generate ONLY the question, no explanations.
    """
            
            question_messages = [
                SystemMessage(content="You are a professional interviewer. Ask relevant, natural follow-up questions."),
                HumanMessage(content=question_prompt)
            ]
            
            question_response = self.model.invoke(question_messages)
            next_question = question_response.content
            
            print(f"\nINTERVIEWER (Q{question_count + 1}):", next_question)
            interview_record.append(f'Interviewer: {next_question}\n')
            
            # Get candidate's answer
            user_input = input("\n YOU: ")
            
            if user_input.lower().strip() == "exit":
                print("\nEnding interview session.")
                break
            
            interview_record.append(f'Candidate: {user_input}\n')
            self.prompt.append(HumanMessage(content=user_input))
            
            # ============= GRADE THE ANSWER =============
            grading_prompt = f"""You are an expert interview evaluator. Grade this candidate's answer.

    JOB REQUIREMENTS:
    {jd_summary}

    INTERVIEW QUESTION:
    {next_question}

    CANDIDATE'S ANSWER:
    {user_input}

    Provide a grade in this EXACT JSON format:
    {{
        "question": "{next_question}",
        "answer": "{user_input[:200]}...",
        "grade": "A/B/C/D/F",
        "score": 0-10,
        "strengths": ["strength1", "strength2"],
        "weaknesses": ["weakness1", "weakness2"],
        "feedback": "Brief constructive feedback",
        "suggested_improvement": "How to improve this answer"
    }}

    Be honest and constructive. Use ONLY this JSON format.
    """
            
            grading_messages = [
                SystemMessage(content="You are an expert interview evaluator. Grade honestly and constructively."),
                HumanMessage(content=grading_prompt)
            ]
            
            try:
                grade_response = self.model.invoke(grading_messages)
                
                import re
                json_match = re.search(r'\{.*\}', grade_response.content, re.DOTALL)
                if json_match:
                    grade_data = json.loads(json_match.group())
                    
                    with open(grades_file, 'r') as f:
                        current_data = json.load(f)
                    
                    current_data["questions"].append(grade_data)
                    
                    with open(grades_file, 'w') as f:
                        json.dump(current_data, f, indent=2)
                    
                    print(f"\n Quick Feedback: Grade: {grade_data.get('grade', 'N/A')} | Score: {grade_data.get('score', 'N/A')}")
                    print(f"   Strengths: {', '.join(grade_data.get('strengths', [])[:2])}")
                    print(f"   Focus on: {', '.join(grade_data.get('weaknesses', [])[:2])}")
            except Exception as e:
                print(f"\nCould not grade answer: {e}")
            
            question_count += 1
        
        # ============= STEP 7: END INTERVIEW =============
        print("\n" + "="*70)
        print("INTERVIEW COMPLETED")
        print("="*70)
        
        # Generate closing remarks
        closing_prompt = f"""You are a professional interviewer. The interview is now complete.
        
    Thank the candidate and briefly explain the next steps professionally.
    Keep it concise and warm.
    """
        
        closing_messages = [
            SystemMessage(content="You are a professional interviewer."),
            HumanMessage(content=closing_prompt)
        ]
        
        closing_response = self.model.invoke(closing_messages)
        print(f"\nINTERVIEWER: {closing_response.content}")
        interview_record.append(f'Interviewer: {closing_response.content}\n')
        
        # ============= STEP 8: GENERATE FINAL REPORT =============
        print("\n" + "="*70)
        print("GENERATING INTERVIEW PERFORMANCE REPORT")
        print("="*70)
        
        # Read all grades
        with open(grades_file, 'r') as f:
            final_data = json.load(f)
        
        # Calculate average score
        scores = [q.get('score', 0) for q in final_data.get('questions', [])]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        # Generate comprehensive report
        report_prompt = f"""You are an interview coach. Create a detailed performance report.

    JOB ROLE: {jd_summary[:300]}

    INTERVIEW SUMMARY:
    - Total Questions: {len(final_data.get('questions', []))}
    - Average Score: {avg_score:.1f}/100

    DETAILED GRADES:
    {json.dumps(final_data.get('questions', []), indent=2)}

    Generate a comprehensive report including:
    1. Overall performance summary
    2. Key strengths (with examples)
    3. Areas for improvement (with examples)
    4. Specific recommendations for each weak area
    5. Preparation tips for future interviews
    6. Final verdict (Strong Hire / Hire / Consider / Not Recommended)

    Format professionally with clear sections.
    """
        
        report_messages = [
            SystemMessage(content="You are an expert interview coach. Create detailed, actionable feedback reports."),
            HumanMessage(content=report_prompt)
        ]
        
        report_response = self.model.invoke(report_messages)
        final_report = report_response.content
        
        # ============= STEP 9: DISPLAY AND SAVE REPORT =============
        print("\n" + "="*70)
        print("INTERVIEW PERFORMANCE REPORT")
        print("="*70 + "\n")
        print(final_report)
        
        # Save report to file
        '''timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f"interview_report_{timestamp}.txt"
        
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("MOCK INTERVIEW PERFORMANCE REPORT\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*70 + "\n\n")
            f.write(final_report)
            f.write("\n\n" + "="*70 + "\n")
            f.write("INTERVIEW TRANSCRIPT\n")
            f.write("="*70 + "\n\n")
            f.write(''.join(interview_record))
        
        print("\n" + "="*70)
        print(f"Full report saved to: {report_filename}")
        print("="*70)'''
        
        # ============= STEP 10: CLEAN UP =============
        # Empty the JSON file
        with open(grades_file, 'w') as f:
            json.dump({"questions": []}, f)
        
        return final_report

    def format_conversation(self, messages):
        """Helper function to format conversation history for prompts."""
        formatted = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                formatted.append(f"Candidate: {msg.content[:200]}")
            elif isinstance(msg, AIMessage):
                formatted.append(f"Interviewer: {msg.content[:200]}")
        return "\n".join(formatted[-6:])