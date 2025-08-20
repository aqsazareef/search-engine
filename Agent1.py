import streamlit as st ## for ui 
from langchain_groq import ChatGroq ## Langchain compatible wrapper for using Groq LLM for chatbased interaction
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper # These wrappers allow the agent to access external knowledge
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun # These are wrapped as tools in langchain agents
from langchain.agents import initialize_agent,AgentType ## This initialize the agent that will reason and decide which tool to use
from langchain.callbacks import StreamlitCallbackHandler 
import os ## Acess the environment variables and file path
from dotenv import load_dotenv ## load API Key from enviornment variables to system enviornment 
from langchain.memory import ConversationBufferMemory

## initiallize Arxiv and wikipedia tools
## creating in arxiv wrapper to define how many results to fetch and how many content from each
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
Wiki =WikipediaQueryRun(api_wrapper=api_wrapper)

## creating a DuckDuckGo search tool for general purpose search
search = DuckDuckGoSearchRun(name = "search")

## Streamlit UI setup
st.title("🔎 Query Genie uses Tools and Agents")
## Creating sidebar
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Please add your API Key:", type="password")

## session state for chat message
## if message dosen't exist in session state,initialize with greeting message
if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {
            "role":"assistant",
            "content": "Hi I am a chatbot who can search the web.How i can help you"
        }
    ]

## loop through all past messages and display time in the chat window
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

## Chat input and preprocessing
## when user input a new message in chat
if prompt := st.chat_input(placeholder="Ask about AI,ML, or Data Science..."):
    ## Append user's message to session state message list
    st.session_state.messages.append({"role":"user","content":prompt})
    ## show the user message in the chat interface
    st.chat_message("user").write(prompt)

## initialized chatgroq llm using provided API
    llm = ChatGroq(
        groq_api_key = api_key,
        model_name= "gemma2-9b-it"
    )

    #Add memory to agent
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    tools = [search,arxiv,Wiki]

## we will create an agent that uses ZERO_SHOT_REACT_DESCRIPTION

    search_agent = initialize_agent(
        tools,
        llm,
        memory=memory,
        agent = AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors = True,
        
    )
    ## get and display the response

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)

        response = search_agent.run(st.session_state.messages,callbacks=[st_cb])

        st.session_state.messages.append({
            "role":'assistant',
            'content': response
        })

        ## Display the assistant's response in the chat ui
        st.write(response)
    