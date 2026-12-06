# LinkedIn Icebreaker Bot

Generate three facts about a professional profile, then ask questions about it using LlamaIndex and IBM Granite. The project includes a terminal interface and a Gradio web interface.

## Project overview

The bot loads the course's mock LinkedIn JSON, splits it into nodes, embeds them with IBM Granite, and builds a VectorStoreIndex. A query engine retrieves relevant nodes, inserts them into a prompt, and asks the configured LLM to generate facts or an answer.

**Use Mock Data for this lab.** The PDF states that Proxycurl is discontinued. A profile URL alone does not fetch that person's profile; mock mode always loads the predefined course fixture. Mock profile data avoids the profile API, but embedding and generation still call Watsonx remotely.

## Chatbot interface

The Gradio interface provides profile inputs, the mock-data option, model selection, and an Initial Facts panel. The Chat tab is used to ask questions after processing the profile.

![LinkedIn Icebreaker Bot — Gradio interface](docs/images/chatbot-interface.png)

## Project structure

```text
01 - AI Icebreaker Bot with LlamaIndex and IBM Granite/
├── app.py
├── config.py
├── main.py
├── README.md
├── requirements.txt
├── test_config.py
├── icebreaker.ipynb
└── modules/
    ├── __init__.py
    ├── data_extraction.py
    ├── data_processing.py
    ├── llm_interface.py
    └── query_engine.py
```

All entry points and config.py are in the same project folder. Run main.py, app.py, and test_config.py from there. Do not put them inside a second nested icebreaker folder or run the modules directly.

## Setup

Use Python 3.11. From this project directory:

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python test_config.py
```

The dependencies follow the starter, except the unavailable and unused `llama-hub==0.0.79.post1` pin has been removed. The FastAPI and Starlette pins preserve the Gradio 4.44.1 template API compatibility described in that file. Installation and `pip check` passed in a temporary Python 3.12 environment. Python 3.11 remains the lab target and has not been tested locally.

In Skills Network, put the project directly in `/home/project/icebreaker`. In a new terminal:

```bash
cd /home/project/icebreaker
source venv/bin/activate
```

The starter configuration uses the Skills Network project. The factories now read `config.py` directly, as in the PDF. Running outside Skills Network requires adapting authentication and project configuration to your own Watsonx account. That adaptation is not included in the lab implementation.

## Component communication

The terminal and Gradio interfaces use the same modules. Profile processing builds the index once; subsequent questions use that index to retrieve evidence and generate an answer.

```mermaid
flowchart TD
    UI["Gradio or terminal"] --> E["data_extraction.py<br/>Load the profile"]
    E --> P["data_processing.py<br/>Split and index"]
    P <-->|Generate embeddings| IBM["IBM watsonx.ai"]
    P --> I["In-memory vector index"]
    UI -->|Question| Q["query_engine.py"]
    Q <-->|Retrieve relevant passages| I
    Q <-->|Send context and generate an answer| IBM
    Q -->|Answer| UI
```

`llm_interface.py` creates the IBM embedding and chat models used for these API calls. `config.py` provides model IDs, parameters, and prompt templates. The arrows summarize communication through those model objects.

### Reading the diagram

1. **Load:** `data_extraction.py` downloads the mock JSON and cleans the profile data.
2. **Index:** `data_processing.py` splits the profile into nodes. The embedding model from `llm_interface.py` calls Watsonx to generate vectors, which the index stores.
3. **Retrieve:** `query_engine.py` uses the index to find profile passages relevant to the question.
4. **Generate:** The query engine combines the question, retrieved context, and prompt template. Its chat model sends the messages to Watsonx and returns the answer.
5. **Display:** `main.py` prints the result; `app.py` displays it in Gradio. Gradio keeps the profile index in `active_indices` for later questions.

`config.py` supplies shared settings. Initial-facts generation uses the same retrieval and generation path as a user question. The discontinued Proxycurl branch is an alternative extraction example; the diagram shows the working mock path. Visible chat history is not passed to the LLM.

## Part 1: Setting up your configuration

In this step, we'll set up the configuration file for our Icebreaker Bot. The `config.py` file centralizes all our settings in one place, making it easier to manage our application parameters.

### Step 1: Open the config.py file

Read [config.py](config.py). The starter configuration is already complete: it holds the Watsonx settings, model IDs, mock data URL, query settings, and both prompt templates.

### Step 2: Define the Prompt Templates

The templates use placeholders like `{context_str}` and `{query_str}` that will be replaced with actual content during execution. Both templates are already defined in `config.py`.

### Step 3: Understanding the Prompt Templates

- **Initial Facts Template:** Requests three career or education facts using only the provided context.
- **User Question Template:** Answers a question using the context and asks the model to say it does not know when the information is unavailable.

### Step 4: Additional Configuration Options (Optional)

`CHUNK_SIZE` controls chunk size. `SIMILARITY_TOP_K` controls how many relevant chunks are retrieved. Smaller chunks support more granular retrieval; retrieving more chunks can provide more context but also introduce irrelevant information.

### Step 5: Save Your Configuration

Save `config.py` if you changed any settings. The project uses the supplied model IDs: `ibm/granite-4-h-small` and `ibm/granite-embedding-278m-multilingual`.

### Testing Your Configuration

Run [test_config.py](test_config.py) from the project root:

```bash
python test_config.py
```

### What We've Accomplished

In this step, we've:

- Set up our service connections
- Defined prompt templates that will guide our LLM's responses
- Configured retrieval parameters for our RAG workflow
- Created a centralized configuration that all our modules can use

Next, we'll implement the data extraction module to fetch LinkedIn profile data using these settings.

## Part 2: Understanding the Core Concepts

### 1. Large Language Models and RAG (Optional - Skip if you already understand these concepts)

LLMs generate text using patterns learned during training. RAG adds external evidence to the prompt: load documents, split them, embed and index the chunks, retrieve relevant context, then generate an answer. Watsonx provides the embedding and language models used here; LlamaIndex connects the processing, retrieval, and generation stages.

### 2. LinkedIn Data Extraction

Please note that while we present both options for extracting profile data in this step, only the mock data option will work in the current app. Nevertheless, we include the API integration example in case you wish to adapt the code for your own development purposes.

#### The Data Extraction Process

When extracting LinkedIn profile data, we're using a REST API to fetch structured information about a user's professional background. The process works as follows:

##### 1. Prepare the request:

- Format the LinkedIn profile URL
- Set up authentication headers with your API key
- Configure parameters (like what data to include)

##### 2. Send the API request:

- Make an HTTP GET request to an API's endpoint
- Pass the profile URL and other parameters

##### 3. Process the response:

- Check if the request was successful (HTTP 200 status)
- Parse the JSON response data
- Clean the data by removing empty values and unwanted fields

##### 4. Structure the data:

The resulting JSON contains sections like:

- Basic information (name, headline, location)
- Work experience
- Education history
- Skills
- Certifications
- Accomplishments

The data extraction is the first step in our RAG pipeline, providing the raw material that we'll later split, index, and query.

#### Option for Mock Data vs. Real API Calls

Our application provides two options for working with LinkedIn profile data:

##### Using Mock Data:

**Advantages:**

- No API key required
- No credit consumption
- Consistent results for testing
- Works offline

**How it works:**

- A pre-generated LinkedIn profile JSON is loaded from a URL
- This data is treated the same as if it came from the API
- All RAG processing steps remain the same

##### Using Real API Calls:

**Advantages:**

- Access to real, up-to-date LinkedIn profiles
- Ability to analyze any public LinkedIn profile
- More diverse and personalized results

**How it works:**

- Your API key authenticates requests
- The API fetches real-time data from LinkedIn
- Each request consumes certain amount of credits from your account

##### Choosing the Right Approach:

**Use mock data for:**

- Learning and development
- Testing your implementation
- Demonstrations without API costs

**Use real API calls for:**

- Analyzing specific profiles of interest
- Production applications
- Situations where up-to-date data is crucial

In the next parts of this tutorial, we'll implement both approaches, allowing you to switch between them easily based on your needs.

#### Clarifications for this implementation

The passage above preserves the course explanation. In this project, only mock extraction is operational: the lab API branch is included, but Proxycurl is discontinued and no replacement profile API is implemented. The real API workflow is background information for a future adaptation.

The current mock is downloaded from `MOCK_DATA_URL`, so it requires Internet. Offline extraction would require a locally saved JSON file and a loader for it. Watsonx embeddings and generation also require network access. The extraction cleanup currently removes certifications along with empty and unrelated fields, so certifications are not included in the indexed profile.

## Part 3: Implementing LinkedIn Profile Data Extraction

In this step, we'll implement the data extraction module that fetches LinkedIn profile data either through API or by using mock data. Only the mock option works with the current lab service.

### Step 1: Examining the data_extraction.py Starter File

Open [modules/data_extraction.py](modules/data_extraction.py). The function `extract_linkedin_profile` accepts the profile URL, an optional API key, and the mock flag, then returns a profile dictionary.

### Step 2: Implement the extract_linkedin_profile Function

The implementation follows these stages:

1. Use the course JSON when `mock=True` or no API key is supplied.
2. Otherwise, prepare the API endpoint, Bearer authentication header, and query parameters.
3. Send an HTTP GET request and check for status `200`.
4. Parse the JSON and remove empty values, unwanted fields, and group image URLs.
5. Return the cleaned dictionary, or an empty dictionary on failure.

The Proxycurl API branch is preserved as an example, but the provider has shut down. The mock is downloaded from a URL and requires Internet.

### What We've Accomplished

In this step, we've:

- Implemented the LinkedIn profile data extraction function
- Added support for both mock data and real API calls
- Added robust error handling and logging
- Cleaned the response data for easier processing

This function forms the foundation of our RAG pipeline, providing the raw data that we'll process, index, and query in the subsequent steps.

## Part 4: Implementing Data Processing for RAG

In this section, we'll implement the data processing module that converts raw LinkedIn profile data into a format suitable for retrieval and question answering. This involves splitting the data into chunks, creating vector embeddings, and storing them in a searchable database.

### Step 1: Examining the data_processing.py Starter File

Open [modules/data_processing.py](modules/data_processing.py). We need to implement three functions:

1. `split_profile_data`: Divides the profile data into manageable chunks.
2. `create_vector_database`: Creates a vector index from the chunks.
3. `verify_embeddings`: Ensures all embeddings were created properly.

### Step 2: Implement the split_profile_data Function

In the traditional RAG framework, after the Loading stage, the next step is Splitting. This involves dividing the data into smaller, manageable chunks that can be efficiently embedded into a vector database and later retrieved for answering user queries.

This function:

- Converts the profile data dictionary to a JSON string.
- Creates a `Document` object from the string.
- Uses a `SentenceSplitter` to divide the text into chunks of size specified in config.
- Returns the resulting nodes.

These nodes represent smaller pieces of profile information that can later be queried. Splitting ensures that our data is indexed in manageable pieces, making it easier for the model to retrieve relevant information based on user queries.

**Implementation clarification:** The document describes approximately 500-character chunks, but LlamaIndex's `SentenceSplitter(chunk_size=500)` measures tokens. The code retains the lab's value and uses the splitter's default overlap.

### Step 3: Implement the create_vector_database Function

In this step, we move to Indexing and Storing these nodes for efficient retrieval. This step is critical for building a foundation for RAG, where we retrieve relevant data to answer user queries.

This function:

- Gets an embedding model from the `llm_interface` module.
- Creates a `VectorStoreIndex` with the nodes and embedding model.
- Returns the index or `None` if an error occurs.

The lab uses `show_progress=True`. No persistence directory is configured; this index is kept in memory for the running application.

### Step 4: Implement the verify_embeddings Function

This function:

- Gets the vector store from the index.
- Gets the list of node IDs.
- Checks if each node has an embedding.
- Returns `True` if none are missing, or `False` on missing embeddings or an error.

The lab checks for `None`; it does not perform a full numerical validation of each vector.

### What We've Accomplished

In this step, we've:

- Implemented the function to split LinkedIn profile data into manageable chunks
- Implemented the function to create a vector database from these chunks
- Implemented the function to verify the embeddings
- Created a test script to validate our implementation

These functions form the core of the indexing phase of our RAG pipeline. With the data now properly processed and indexed, we can move on to implementing the query engine that will generate responses based on this indexed data.

## Part 5: Implementing the interface to IBM watsonx.ai's language and embedding models

### Step 1: Examining the llm_interface.py Starter File

Open [modules/llm_interface.py](modules/llm_interface.py). It provides factories for embeddings and the LLM, plus a function to switch the configured model.

### Step 2: Implement the Embedding Model Function

`create_watsonx_embedding` creates `WatsonxEmbeddings` using the model ID, URL, and project ID from `config.py`. `truncate_input_tokens=512` limits the text read by the embedding model. Splitter and model tokenization may differ, so truncation can still remove text.

### Step 3: Implement the Language Model Function

`create_watsonx_llm` configures the generation model and returns the PDF's `WatsonxChatLLM` adapter. Its metadata marks it as a chat model, and its `chat` method sends role-based messages through the Watsonx chat API.

The chat request forwards `temperature`, `max_tokens`, and `top_p`. The factory retains `decoding_method`, `min_new_tokens`, and `top_k` from the lab, but those text-generation parameters do not apply to the chat request.

### Step 4: Implement Model Switching Functionality

`change_llm_model` updates `config.LLM_MODEL_ID` and logs the change. This setting is global to the process, rather than isolated for each user.

### What We've Accomplished

In this step, we've:

- Set up the interface to both IBM watsonx embedding and language models
- Configured key generation parameters including temperature and decoding methods
- Implemented a model switching function for easy experimentation
- Created a clean abstraction layer that hides the complexity of connecting to AI services

This LLM interface serves as the intelligence layer of our Icebreaker Bot, enabling both the semantic understanding of LinkedIn profiles through embeddings and the generation of personalized icebreakers through the language model.

## Part 6: Creating the query engine

A query engine retrieves relevant information, formats it into a prompt, and uses the LLM to generate a response based on that context.

### Step 1: Examining the query_engine.py Starter File

Open [modules/query_engine.py](modules/query_engine.py). It implements initial facts and answers to user questions.

### Step 2: Implement the Fact Generation Function

`generate_initial_facts` creates the LLM with a 500-token output budget, builds the facts prompt, and creates a query engine with `SIMILARITY_TOP_K`. It asks for three career or education facts and returns the response text.

### Step 3: Implement the Question Answering Function

`answer_user_query` uses a 250-token output budget and the question template. It creates a retriever, retrieves nodes, builds `context_str`, then queries the engine and returns the Response object.

**Implementation clarification:** The lab does not pass that manually built `context_str` to the engine. The engine performs retrieval again. Both query functions return friendly strings on failure, although callers normally expect a Response object for question answers.

### What We've Accomplished

In this step, we've:

- Implemented the core query engine for our Icebreaker Bot
- Created functions for generating interesting facts and answering specific questions
- Set up the RAG pipeline to retrieve relevant context before generating responses
- Added robust error handling and logging
- Configured different LLM parameters for different types of queries

This query engine is the heart of our application, connecting the indexed LinkedIn data with the LLM to generate personalized, accurate responses. In the next section, we'll integrate these components into a complete application with a user interface.

## Part 7: Building command-line interface (CLI) application

### Step 1: Examining the main.py Starter File

Open [main.py](main.py). It orchestrates the profile pipeline and provides a terminal question loop.

### Step 2: Implement the Process LinkedIn Function

`process_linkedin` extracts the profile, splits it into nodes, creates the index, verifies embeddings, generates initial facts, and starts the chatbot interface.

### Step 3: Implement the Chatbot Interface

`chatbot_interface` reads questions, calls `answer_user_query`, and prints answers. The lab includes a one-second typing delay. Type `exit`, `quit`, or `bye` to stop.

### Step 4: Create the Main Entry Point

`main` parses `--url`, `--api-key`, `--mock`, and `--model`, collects missing inputs, and starts processing.

### Testing the Complete CLI Workflow

```bash
python main.py --mock
```

The lab still asks for a profile URL with `--mock`; press Enter to use the default. Run `python main.py` to use the interactive prompts.

### What We've Accomplished

In this step, we've:

- Implemented a comprehensive main application that orchestrates all our modules
- Created a function that processes LinkedIn profiles from start to finish
- Built a simple but effective chatbot interface for user interaction
- Added command-line argument parsing for flexible usage
- Included timing and logging for better debugging and monitoring
- Added robust error handling throughout the application

The main.py file serves as the glue that connects all our components, providing a seamless user experience from profile URL to personalized icebreakers and conversations.

### Next Steps

With our CLI application complete, users can now interact with the Icebreaker Bot directly from the terminal. However, a web-based interface would make the bot even more accessible and user-friendly. In the next section, we'll build a Gradio web interface that provides all the same functionality with a graphical user interface.

## Part 8: Building a user-friendly web interface with Gradio

### Step 1: Examining the app.py Starter File

Open [app.py](app.py). The interface contains a profile-processing tab and a chat tab.

### Step 2: Import the Necessary Libraries and Our Modules

Gradio builds the UI, `uuid` creates session IDs, and the project modules provide extraction, processing, and querying. `active_indices` stores each processed index by its session ID.

### Step 3: Implement the Profile Processing Function

`process_profile` selects the model, loads the profile, splits and indexes it, verifies embeddings, and generates facts. It stores the index under a new session ID and returns the facts and ID to the UI.

### Step 4: Implement the Chat Function

`chat_with_profile` checks the session, gets its index, answers the question, and appends the answer to the displayed history. Displayed history is not sent to the LLM as conversation memory.

### Step 5: Create the Gradio Interface

`create_gradio_interface` builds the input fields and tabs, then connects button clicks and textbox submission to the callbacks. Select **Use Mock Data**, leave the API key empty, and choose the model before processing.

### Step 6: Launch the Interface

```bash
python app.py
```

The server listens on `0.0.0.0:5000`. In Skills Network, open **Launch Application**, enter **5000**, and select **Your Application**. On a local computer, use http://127.0.0.1:5000. Keep the terminal running and stop the server with Control + C.

## Explanatory notebook

[icebreaker.ipynb](icebreaker.ipynb) explains the stages and calls the same modules. Select a Python 3.11 kernel with the requirements installed. Install `ipykernel` separately if needed. The notebook has no saved execution outputs and has not been run end to end.

## Implementation notes

The Python modules now follow the supplied PDF's lab workflow. Where code lines are clipped in the PDF, the supplied starter and linked repository provide the missing syntax. Explanatory comments are retained. The unused, unavailable `llama-hub==0.0.79.post1` dependency remains excluded so installation can succeed.

## Troubleshooting

| Problem | Check |
| --- | --- |
| No module named config | Run entry points from the project root; keep config.py beside them |
| Notebook cannot import modules | Open the notebook with this project as its working directory |
| Nothing answers on port 5000 | Keep app.py running and use the launcher with port 5000 |
| Mock data fails to load | Check access to the configured fixture URL and its JSON response |
| Model authorization error | Verify endpoint, credentials, project, and model availability |
| Repeated prompt instead of answer | Ensure the PDF chat adapter is used for the instruct model |
| Missing answer evidence | Inspect retrieved nodes and distinguish mock profile content from the entered URL |
| Gradio page template error | Keep the supplied FastAPI and Starlette pins |

## Interview preparation

> I built a profile-based RAG prototype with LlamaIndex and IBM Granite. The application loads mock profile JSON, splits it into nodes, creates embeddings, and builds a vector index. A query engine retrieves evidence and uses task-specific prompts to generate facts or answer questions. The CLI and Gradio interfaces reuse the same modules. The web interface retains an index for each processed session, but production use would require model isolation, index cleanup, verified sources, and evaluation.

Important distinctions: mock data is not live LinkedIn search; retrieval is separate from generation; similarity_top_k is separate from generation top_k; visible chat history is not automatically conversational memory; a prompt requiring factual answers is not an accuracy guarantee.

## Validation

All Python files and notebook code cells pass syntax checks. Dependency installation and `pip check` passed in a temporary Python 3.12 environment after removing the unavailable `llama-hub` pin. Extraction branches were checked with mocked HTTP responses. The earlier callback checks applied to the previous adapted implementation; they do not validate the newly restored lab callbacks. Real Watsonx calls, Gradio startup, and notebook execution remain unverified.

## Fidelity to the lab and known limitations

The extraction module includes both the mock path and the discontinued Proxycurl API example. Processing uses `show_progress=True` and the lab's embedding verification. Watsonx factories use `config.py` directly and the PDF's `WatsonxChatLLM` adapter. Question answering explicitly retrieves nodes and builds `context_str` before querying the engine. The CLI retains the typing delay and interactive URL prompt; the UI verifies embeddings and uses the lab session checks. Package exports are provided in `modules/__init__.py`.

The original lab has limitations that are intentionally documented here:

- `context_str` is built for demonstration but is not passed to the query engine; querying the engine performs retrieval again.
- Query functions return strings on failure, while the CLI and UI normally expect a Response object with `.response`.
- Failed initial-facts generation can still be presented under a successful profile-processing message.
- `--mock` still asks for a URL; press Enter to use the default profile.
- Chat history is displayed but is not sent to the LLM. Model selection is global, and session indices have no expiry.

These behaviors follow the educational lab. Runtime hardening would be a separate change.

## Source materials

- Supplied lab PDF: Build an AI Icebreaker Bot with LlamaIndex & IBM Granite.
- Starter code supplied in this conversation.
- [Starter repository](https://github.com/HaileyTQuach/icebreaker)
