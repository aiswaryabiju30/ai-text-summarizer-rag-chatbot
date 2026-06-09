from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

from transformers import T5ForConditionalGeneration, T5Tokenizer

t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
t5_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

vector_store = None

def load_pdf(file_path: str):
    global vector_store
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    vector_store = FAISS.from_documents(chunks, embeddings)
    return len(chunks)

def answer_question(question: str):
    if vector_store is None:
        return "Please upload a PDF first!"
    docs = vector_store.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in docs])
    prompt = f"Answer based on context:\n{context}\n\nQuestion: {question}\nAnswer:"
    inputs = t5_tokenizer(prompt, return_tensors="pt", 
                      max_length=512, truncation=True)
    outputs = t5_model.generate(inputs["input_ids"], 
                             max_length=200)
    return t5_tokenizer.decode(outputs[0], 
                           skip_special_tokens=True)