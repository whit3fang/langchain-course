import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai  import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from operator import itemgetter



print('Initializing components...')

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-4.1-mini")

vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings
)

retreiver = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:
    """
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(q:str):
    docs = retreiver.invoke(q)

    context = format_docs(docs)

    messages = prompt_template.format(context=context, question=q)

    response = llm.invoke(messages)

    return response.content

def create_retrieval_chain_with_lcel():
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retreiver | format_docs
        )
        | prompt_template | llm | StrOutputParser()
    )
    return retrieval_chain


if __name__ == '__main__':
    query = "What is pinecone in machine learning?"

    # result_raw = llm.invoke([HumanMessage(content=query)])
    #
    # print('NON RAG ANSWER:')
    # print(result_raw.content)
    #
    # print('-' * 20)
    # print('NON LCEL RAG ANSWER:')
    # print(retrieval_chain_without_lcel(query))

    print('-' * 20)
    print('LCEL RAG ANSWER:')
    chain_with_lcel = create_retrieval_chain_with_lcel()
    r = chain_with_lcel.invoke({"question": query})
    print(r)



