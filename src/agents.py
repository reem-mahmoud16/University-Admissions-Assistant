from langchain.agents import create_agent
from src.RAG_pipline import RAG_pipeline
from langchain_core.tools import StructuredTool
from src.llm import LLM
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from src.prompt_temps import *
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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
    def __init__(self, rebuild_RAG:bool = False):
        self.llm = LLM().get_llm()
        self.rag_agent_tool = RAGAgent(rebuild_RAG).get_rag_agent_tool()
        self.researcher_agent_tool = ResearcherAgent().get_researcher_agent_tool()
        self.memory = ConversationBufferWindowMemory(
            k=8,
            memory_key="chat_history",
            return_messages=True,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", supervisor_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        supervisor_agent = create_tool_calling_agent(
            llm=self.llm,
            tools=[self.rag_agent_tool, self.researcher_agent_tool],
            prompt=prompt,
        )
        self.supervisor_agent = AgentExecutor(
            agent=supervisor_agent,
            tools=[self.rag_agent_tool, self.researcher_agent_tool],
            memory=self.memory,
        )
        self.supervisor_prompt = supervisor_user_prompt

    def get_raw_answer(self, user_input: str, last_feedback: str = "") -> str:
        formatted_input = self.supervisor_prompt.format(
            user_input=user_input,
            last_feedback=last_feedback or "None (first attempt)",
        )
        result = self.supervisor_agent.invoke({"input": formatted_input})
        return result["output"]

class WriterOutput(BaseModel):
    draft: str = Field(description="Clear, well-structured answer grounded in findings.")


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
    def __init__(self, rebuild_RAG:bool = False):
        self.supervisor_agent = SupervisorAgent(rebuild_RAG)
        self.writer_agent = WriterAgent()
        self.reviewer_agent = ReviewerAgent()

    def ask(self, user_question:str) -> str:
        max_retries = 3
        loop_tries = 0
        last_feedback = ""
       
        while True:
            raw_answer = self.supervisor_agent.get_raw_answer(user_question, last_feedback)
            rewritten_answer = self.writer_agent.write_draft(question=user_question, raw_answer=raw_answer)
            review_result = self.reviewer_agent.review_draft(
                question=user_question,
                raw_answer=raw_answer,
                draft=rewritten_answer.draft,
            )
            loop_tries += 1
            if review_result.approved:
                return rewritten_answer.draft
            elif loop_tries >= max_retries:
                 return f"Unable to produce an approved answer after {max_retries} attempts \nLast feedback: {review_result.feedback}"
            last_feedback = review_result.feedback
            
    