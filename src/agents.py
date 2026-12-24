from langchain.agents import create_agent
from src.RAG_pipline import RAG_pipeline
from langchain_core.tools import StructuredTool
from src.llm import LLM
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from src.prompt_temps import *
from langchain_classic.memory import ConversationSummaryMemory
from dotenv import load_dotenv
load_dotenv()

class RAGAgent:
    def __init__(self, rebuild_index = False):
        self.llm = LLM().get_llm()
        self.rag = RAG_pipeline()
        if rebuild_index:
            self.rag.full_pipeline()

        rag_search_tool = self.get_search_documents_tool()
        self.rag_agent = create_agent(model=self.llm, tools=[rag_search_tool], system_prompt=rag_agent_system_prompt)
        
    def search_documents(self, query: str) -> str:
            """Search indexed documents for relevant passages with source and page citations."""
            return self.rag.get_context(query, candidate_count=10, final_count=4)
    
    def get_search_documents_tool(self):
        search_tool = StructuredTool.from_function(
                    func=self.search_documents,
                    name="search_documents",
                    description=(rag_search_tool_description),
                )
        return search_tool

    def ask_rag(self, question: str) -> str:
        result = self.rag_agent.invoke(
                            {"messages": [{"role": "user", "content": question}]}
                        )["messages"][-1].content
        return result

    def get_rag_agent_tool(self):
        rag_agent_tool = StructuredTool.from_function(
                        func=self.ask_rag,
                        name="Ask_RAG_Agent",
                        description=(rag_search_tool_description),
                    )
        return rag_agent_tool


class ResearcherAgent:
    def __init__(self):
        self.llm = LLM().get_llm()
        general_search_tool = TavilySearch(max_results=5)
        self.researcher_agent = create_agent(model=self.llm, tools=[general_search_tool], system_prompt=web_search_agent_system_prompt)

    def ask_researcher(self, question:str) -> str:
        result = self.researcher_agent.invoke(
                            {"messages": [{"role": "user", "content": question}]}
                        )["messages"][-1].content
        return result
    
    def get_researcher_agent_tool(self):
        researcher_agent_tool = StructuredTool.from_function(
                        func=self.ask_researcher,
                        name="Ask_Researcher_Agent",
                        description=(web_search_tool_description),
                    )
        return researcher_agent_tool


class SupervisorAgent:
    def __init__(self):
        self.llm = LLM().get_llm()
        self.rag_agent_tool = RAGAgent().get_rag_agent_tool()
        self.researcher_agent_tool = ResearcherAgent().get_researcher_agent_tool()
        self.supervisor_agent = create_agent(
             model=self.llm, 
             tools=[self.rag_agent_tool, self.researcher_agent_tool], 
             system_prompt=supervisor_system_prompt)
        self.supervisor_prompt = supervisor_user_prompt
        
    def get_raw_answer(self, user_input:str, last_feedback:str = "", chat_history: str = "") -> str:
            messages = self.supervisor_prompt.format_messages(
                user_input=user_input,
                last_feedback=last_feedback or "None (first attempt)",
                chat_history=chat_history or "None",
            )
            result = self.supervisor_agent.invoke({"messages": messages})
            return result["messages"][-1].content


class WriterOutput(BaseModel):
    draft: str = Field(description="Clear, well-structured answer grounded in findings.")
    citations: list[str] = Field(default_factory=list, description="Sources or pages referenced.")


class WriterAgent:
    def __init__(self):
        self.llm = LLM().get_llm()
        self.writer_prompt = writer_user_prompt
        self.writer_chain = self.writer_prompt | self.llm.with_structured_output(WriterOutput)

    def write_draft(self, question:str ,raw_answer:str) -> WriterOutput:
            result = self.writer_chain.invoke({
                "question": question,
                "raw_answer": raw_answer,
            })
            return result


class ReviewerOutput(BaseModel):
    approved: bool = Field(description="True only if accurate, complete, and grounded.")
    feedback: str = Field(description="Specific fixes if not approved; empty string if approved.")

class ReviewerAgent:
    def __init__(self):
        self.llm = LLM().get_llm()
        self.reviewer_prompt = reviewer_user_prompt
        self.reviewer_chain = self.reviewer_prompt | self.llm.with_structured_output(ReviewerOutput)
    
    def review_draft(self, question: str, raw_answer: str, draft: str) -> ReviewerOutput:
        result =  self.reviewer_chain.invoke({
            "question": question,
            "raw_answer": raw_answer,
            "draft": draft,
        })
        return result
 

class AgentsFlow:
    def __init__(self):
        self.supervisor_agent = SupervisorAgent()
        self.writer_agent = WriterAgent()
        self.reviewer_agent = ReviewerAgent()
        self.memory = ConversationSummaryMemory(
            llm=self.supervisor_agent.llm,
            memory_key="chat_history",
            return_messages=False,
        )

    def ask(self, user_question:str) -> str:
        max_retries = 3
        loop_tries = 0
        last_feedback = ""
        history_summary = self.memory.load_memory_variables({}).get("chat_history", "")

        while True:
            raw_answer = self.supervisor_agent.get_raw_answer(user_question, last_feedback, chat_history=history_summary)
            rewritten_answer = self.writer_agent.write_draft(question=user_question, raw_answer=raw_answer)
            review_result = self.reviewer_agent.review_draft(
                question=user_question,
                raw_answer=raw_answer,
                draft=rewritten_answer.draft,
            )
            loop_tries += 1
            if review_result.approved:
                self.memory.save_context(
                    {"input": user_question},
                    {"output": rewritten_answer.draft},
                )
                return rewritten_answer.draft
            elif loop_tries >= max_retries:
                 return f"Unable to produce an approved answer after {max_retries} attempts \nLast feedback: {review_result.feedback}"
            last_feedback = review_result.feedback
            
    