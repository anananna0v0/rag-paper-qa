from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()


def load_and_chunk_pdf(pdf_path: str):
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    return chunks


def build_vector_store(chunks):
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def build_qa_chain(vector_store):
    llm = ChatOpenAI(model="gpt-5-mini", temperature=0)

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 30}
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False,
    )

    return qa_chain


def is_summary_query(query: str) -> bool:
    lowered = query.lower()
    summary_keywords = [
        "summary",
        "summarize",
        "overview",
        "tldr",
        "tl;dr",
        "main idea",
        "main contribution",
    ]
    return any(keyword in lowered for keyword in summary_keywords)


def summarize_paper(chunks, max_chunks: int = 40):
    selected_chunks = chunks[:max_chunks]
    context = "\n\n".join(chunk.page_content for chunk in selected_chunks)

    prompt = PromptTemplate(
        input_variables=["context"],
        template="""You are a research assistant.
Use the provided paper excerpts to produce a concise but complete summary with these sections:
1) Problem
2) Approach
3) Main findings
4) Limitations

If a section is missing from the excerpts, write "Not clearly stated in provided excerpts" for that section.

Paper excerpts:
{context}

Summary:"""
    )

    llm = ChatOpenAI(model="gpt-5-mini", temperature=0)
    response = llm.invoke(prompt.format(context=context))

    return {
        "result": response.content,
        "source_documents": selected_chunks,
    }


# Quick test
if __name__ == "__main__":
    chunks = load_and_chunk_pdf("test.pdf")
    vector_store = build_vector_store(chunks)
    qa_chain = build_qa_chain(vector_store)

    query = "What problem does this paper try to solve?"
    result = qa_chain.invoke({"question": query})

    print(f"Question: {query}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources used:")
    for i, doc in enumerate(result['source_documents']):
        print(f"\n--- Source {i+1} (page {doc.metadata['page']}) ---\n{doc.page_content}")