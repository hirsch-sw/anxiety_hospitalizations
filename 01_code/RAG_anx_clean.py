# Import the necessary modules from the Streamlit and LangChain packages
## Import keys
import getpass
import os

## Create doc list by running OCR on PDFs
import pypdfium2 as pdfium
import pytesseract
from PIL import Image

## Create vectorstore
from langchain_text_splitters import RecursiveCharacterTextSplitter # Make chunks
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

# Build model
## Create retriever
from langchain_classic.tools.retriever import create_retriever_tool

## Build nodes
from langchain_openai import OpenAI
from langgraph.graph import MessagesState
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.messages import convert_to_messages

## Compile graph
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

## Build app
import streamlit as st

# Preparation
# To run this script, you need an OpenAI key and you must have downloaded and 
# installed Tesseract on your machine (for OCR). Documents are read from
# a local library, rather than pulled directly from the links provided in the
# assignment.

# This model mostly uses OpenAI and the LangChain (LangGraph) environment, 
# except when that was not feasible.

## Get/set OpenAI key
def _set_env(key: str):
    if key not in os.environ:
        os.environ[key] = getpass.getpass(f"{key}:")

_set_env("OPENAI_API_KEY")


## Create vectorstore and retriever tool

### Pull documents
docpath = r"your/path/to/docs"
alldocs = os.listdir(docpath)
full_path = []
for a in alldocs:
    full_path.append(os.path.join(docpath, a))

### Make a list of PDFs
docs_pdf = []
for f in full_path:
    docs_pdf.append(pdfium.PdfDocument(f))

### Flatten the list
docs_list = [item for sublist in docs_pdf for item in sublist]

### Give a path to the location of Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract'

### Transform each page into an image and run OCR on each image to get each page
### as a text string
for d in range(len(docs_list)):
    bitmap = docs_list[d].render(scale=1, rotation=0)
    pil_image = bitmap.to_pil()
    docs_list[d] = pytesseract.image_to_string(pil_image)

### Split each text into chunks. The RecursiveCharacterTextSplitter is better at
### respecting paragraphs, words, etc.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, chunk_overlap=25, is_separator_regex=True
)
doc_splits = text_splitter.create_documents(docs_list)

### Create a vectorstore for the retriever tool... this takes a minute.
### There may be other embeddings that are faster, but Hugging Face is free.
vectorstore = InMemoryVectorStore.from_documents(
    documents=doc_splits, embedding=HuggingFaceEmbeddings()
)

### Create a retriever tool from the vector store. The title and description will
### be used as a prompt, so they should accurately reflect the purpose of the 
### retriever.
retriever = vectorstore.as_retriever()
retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_treatment_guidelines",
    "Search and return guidelines, including risks, warnings, indications, and \n"
    "contraindications, for treating anxiety with pharmaceutical medications",
)


# First node: generate_query_or_respond
# Second node: retrieve using the retriever
## The first node in our graph takes the input and decides whether it can be answered
## using a general LLM or if it needs our specialized retriever.
## If the first node activates the specialized context from our retriever, the
## second node retrieves the relevant documents.

### Define a "go between" model to handle this task
response_model = init_chat_model("gpt-4o", temperature=0)

### Create a function using a prompt that defines the logic that will sort specialized
### from non-specialized questions. If a specialized response is needed, it will
### identify the retriever and the queries required to answer the question;
### otherwise, it will send the message directly to the general LLM, which will
### answer on its own.
def generate_query_or_respond(state: MessagesState): #MessagesState keeps track of current model inputs
    """Call the model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool or simply respond to the user.
    """
    response = (
        response_model
        .bind_tools([retriever_tool]).invoke(state["messages"])  
    )
    return {"messages": [response]}

# Grade documents
## This function, also built on a prompt, supports the next node in determining
## whether to rewrite the question offered based on how relevant the documents 
## retrieved are.

### Give directions to the grader
GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)

### Create a GradeDocuments class to contextualize the grade_documents function,
### which evaluates the documents as 0 or 1 based on the criteria set forth in the
### GRADE_PROMPT
class GradeDocuments(BaseModel):  
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )

#### Define a grader model
grader_model = init_chat_model("gpt-4o", temperature=0)


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context) # invokes the GRADE_PROMPT
    response = ( # evaluates documents with GRADE_PROMPT
        grader_model
        .with_structured_output(GradeDocuments).invoke(  
            [{"role": "user", "content": prompt}]
        )
    )
    score = response.binary_score

    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"

# Third node: rewrite_question
## This function is invoked when the documents pulled receive a low score
## and improves the question so better documents can be found. This follows a
## similar mechanism as before, where a prompt is used to activate another model,
## whose output determines the output of the node.

REWRITE_PROMPT = ( # prompt for function
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question:"
)


def rewrite_question(state: MessagesState):
    """Rewrite the original user question."""
    messages = state["messages"]
    question = messages[0].content
    prompt = REWRITE_PROMPT.format(question=question) # pulls prompt
    response = response_model.invoke([{"role": "user", "content": prompt}]) # generates response based on our MessagesState, prompt, and response model
    return {"messages": [response]}

# Fourth node: generate_answer
## Now, provided that the prompt was specialized, this node takes either the
## original prompt or the rewritten prompt and pulls in the retrieved context with
## the general LLM to provide an answer.
GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)


def generate_answer(state: MessagesState):
    """Generate an answer."""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context) # prompt incorporates context
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}

# Create graph
## This graph determines the flow of logic and tasks between nodes, which is really
## what allows us to fine-tune this model.

### Define the graph of the current model state
workflow = StateGraph(MessagesState)

### Define the nodes we will cycle between. Nodes are the actions we take.
workflow.add_node(generate_query_or_respond) # First
workflow.add_node("retrieve", ToolNode([retriever_tool])) # Second
workflow.add_node(rewrite_question) # Third
workflow.add_node(generate_answer) # Fourth

### Define our first node as a conditional edge that may or may not be activated,
### depending on the question asked. Edges are the links between actions.
workflow.add_edge(START, "generate_query_or_respond")

### Decide whether to retrieve
workflow.add_conditional_edges(
    "generate_query_or_respond",
    # Assess LLM decision (call `retriever_tool` tool or respond to the user)
    tools_condition, # function from langgraph.prebuilt
    {
        # Translate the condition outputs to nodes in our graph
        "tools": "retrieve",
        END: END,
    },
)

### Edges taken after the `action` node is called.
workflow.add_conditional_edges(
    "retrieve",
    grade_documents, # assesses agent decision with the function we defined earlier
)
workflow.add_edge("generate_answer", END) # anchors "generate_answer" as the final node
workflow.add_edge("rewrite_question", "generate_query_or_respond") # connects the third
# and first nodes to loop back

# Compile the graph! This is our model.
graph = workflow.compile()

# Define a function that takes a text string as input and outputs the result
# of the final node. 
# RAG_model only offers an answer if the question requires specialized
# documents. Please see RAG_model_full for a model that prints the full
# graph stream.

def RAG_model(input_text):
    for chunk in graph.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": input_text,
                }
            ]
        }
    ):
        for node, update in chunk.items():
            if node == 'generate_answer':
                update["messages"][0].pretty_print()
                
def RAG_model_full(input_text):
    for chunk in graph.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": input_text,
                }
            ]
        }
    ):
        for node, update in chunk.items():
            print("Update from node", node)
            update["messages"][0].pretty_print()
            print("\n\n")

# Create a streamlit app!
## Note: this is very basic, and very, very slow, so I recommend using the
## RAG_model and RAG_model_full functions directly. (I think streamlit is reloading 
## the vectorstore each time a question is asked.)
## I have launched it with python -m streamlit run \your\path\to\RAG_anx_clean.py
## from a CLI.

### Set the title of the Streamlit application
st.title('Retrieval-Augmented Generation Model for Anxiety Treatment Guidelines')

### Create an API key object
openai_api_key = os.environ['OPENAI_API_KEY']

### Create a wrapper to generate a response using our RAG model
def generate_response(input_text):
	st.info(RAG_model(input_text))

### Create a form in the Streamlit app for user input
with st.form('my_form'):
	# Add a text area for user input
	input_text = st.text_area('Enter text:', '') 
	# Add a submit button for the form
	submitted = st.form_submit_button('Submit')
	# Display a warning if the entered API key does not start with 'sk-'
	if not openai_api_key.startswith('sk-'):
		st.warning('Please enter your OpenAI API key!')
	# If the form is submitted and the API key is valid, generate a response
	if submitted and openai_api_key.startswith('sk-'):
		generate_response(input_text)
