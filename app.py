from langchain import HuggingFaceHub
from thirukkuraldb import VectorDBManager
import gradio as gr
import pandas as pd
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from sentence_transformers import SentenceTransformer
from langchain.prompts.chat import ChatPromptTemplate
import re
import key


if __name__ == "__main__":
   # Initialize the class
   db_manager = VectorDBManager("http://localhost:8080")

   ll_model = HuggingFaceHub(repo_id = "microsoft/Phi-3.5-mini-instruct",model_kwargs={"temperature":0.6,"max_length":256})
   prompt_template = PromptTemplate(input_variables=["Question"],
                                    template="if this '{Question}' is not a clear question ask for and give some suggestions related to this question")
   follow_up_chain = prompt_template | ll_model
   

   template="Your are a helpful assistant which transforms given explanation into easy language."
   human_template="{text}"
   chatprompt=ChatPromptTemplate.from_messages([
      ("system",template),
      ("human",human_template)
   ])

   chain = chatprompt | ll_model

   '''
   #model = SentenceTransformer("all-MiniLM-L6-v2")
   #Create the schema (this is a one-time operation)
    db_manager.create_schema()
   
   #reading data from csv

   df = pd.read_csv("thirukkural.csv")
   for _, row in df.iterrows():
     data =db_manager.add_data(row)
     print(data)
   '''

   def chat_response(query,history = None):

      respo_txt = ""
      explanation = query+" "
      data = db_manager.findby_vector(query)
      
      for entry in data:
         respo_txt += entry["verse"] + "\n" + entry["translation"] + "\n\n"
         explanation += entry["explanation"]
         couplat = entry["explanation"]
         emb1 = db_manager.model.encode(query)
         emb2 = db_manager.model.encode(couplat)
         similarity = db_manager.model.similarity(emb1, emb2)
         if  similarity[0][0] < 0.4 :
               #op = follow_up_chain.invoke(query)
               return "Please write relavent and more descriptive query"
         
      op = chain.invoke(explanation)

      pattern = r"(?s).*?(?=Assistant)"
      new_text = re.sub(pattern, "" , op)

      return respo_txt + new_text
   print(chat_response("what is love"))

   gr.ChatInterface(
      chat_response,
      chatbot=gr.Chatbot(height=300),
      textbox=gr.Textbox(placeholder="Ask any Question Releted to life and exprience",container=False, scale=7),
      title="Thirukkural GPT",
      description="Ask Question about the Thirukkural",
      cache_examples=True,
      retry_btn=None,
   ).launch()


   '''
   response = db_manager.query_data("Explanation :There can be no greater source of good than (the practice of) virtue; there can be no greater source of evil than the forgetfulness of it. ")
   response = response[0]
   print(type(response))
   for key in response:
      print(key)

   for key,value in response.items():
      print(f'{key} : {value}')

   
   
   a = db_manager.semantic_search("what is friendship about")
   print(a)

   def user_query(txt,history):
      response = db_manager.query_data("Explanation :There can be no greater source of good than (the practice of) virtue; there can be no greater source of evil than the forgetfulness of it. ")
      return response[0]['translation']
 

   print("\n\n\n ")
   data = []
   result = db_manager.list_all_data()
   for s in result:
      data.append(s["explanation"])
      
   embeddings = model.encode(data)
   print(embeddings.shape)

   query = "what is love"
   query = model.encode([query])
   similarities = model.similarity(embeddings, query)
   index = np.argmax(similarities)
   print(data[index])
   '''

