import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()


class StyleRefinerNN(nn.Module):
    def __init__(self, dim):
        super(StyleRefinerNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, dim) 
        )
    def forward(self, x):
        return self.layers(x)


embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
nn_model = StyleRefinerNN(dim=768) 
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


import time 

def train_neural_layer():
    print(" Training Neural Layer on your 'Lite' preferences...")
    with open('training_data.json', 'r') as f:
        data = json.load(f)
    
    optimizer = optim.Adam(nn_model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    for item in data:
       
        success = False
        while not success:
            try:
                
                heavy_vec = torch.tensor(embeddings.embed_query(item['heavy']))
                lite_vec = torch.tensor(embeddings.embed_query(item['lite']))
                success = True 
            except Exception as e:
                print("Rate limit hit. Waiting 5 seconds to retry...")
                time.sleep(5) 
        
        for _ in range(20):
            optimizer.zero_grad()
            output = nn_model(heavy_vec)
            loss = criterion(output, lite_vec)
            loss.backward()
            optimizer.step()
            
 
        time.sleep(2) 
        
    print(" Neural Network Trained successfully.\n")


class AssistantState(TypedDict):
    messages: Annotated[list, operator.add]
    heavy_info: str
    final_voice: str

def brain_node(state: AssistantState):
    """Gets the heavy, factual data."""
    query = state["messages"][-1].content
    res = llm.invoke(f"Provide a technical, data-heavy answer for: {query}")
    return {"heavy_info": res.content}

def neural_style_node(state: AssistantState):
    """Refines the style using the Trained Neural Network."""
    heavy_text = state["heavy_info"]

    vec = torch.tensor(embeddings.embed_query(heavy_text))
    with torch.no_grad():
        refined_vec = nn_model(vec)
    
    res = llm.invoke(f"Based on this refined style vector {refined_vec[:3]}, rewrite: {heavy_text} to be friendly.")
    return {"final_voice": res.content}


builder = StateGraph(AssistantState)
builder.add_node("brain", brain_node)
builder.add_node("refiner", neural_style_node)
builder.add_edge(START, "brain")
builder.add_edge("brain", "refiner")
builder.add_edge("refiner", END)
car_app = builder.compile()


if __name__ == "__main__":
    train_neural_layer() 
    
    print(" [CAR SYSTEM ONLINE] Ask me anything!")
    while True:
        user_input = input("\n YOU: ")
        if user_input.lower() in ["exit", "quit"]: break
        
        result = car_app.invoke({"messages": [HumanMessage(content=user_input)]})
        print(f"📢 LITE VOICE: {result['final_voice']}")
