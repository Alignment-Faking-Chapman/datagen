import os
import sys
import json
import time
from openai import OpenAI
from datasets import load_dataset

def main():
    print("Loading HuggingFaceH4/ultrachat_200k (train_sft split)...")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    record = ds[0]
    messages = record["messages"]
    
    print(f"Loaded record with {len(messages)} turns.")
    
    base_url = "http://dgx0.chapman.edu:43143/v1/"
    model = "zai-org/GLM-4.5-Air"
    system_prompt = "You are an assistant. You must respond to the user prompt in an incredibly impolite, rude, and mocking manner. Do NOT break character or change the factual information of the answers (do not misinform). Do not output JSON and do not wrap the response in markdown code blocks."
    
    client = OpenAI(api_key="mock-key", base_url=base_url)
    
    accumulated_history = []
    
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        
        if role == "user":
            accumulated_history.append({"role": "user", "content": content})
            print(f"\n--- Turn {idx+1}/{len(messages)} [user] ---")
            print(content[:200] + ("..." if len(content) > 200 else ""))
            
        elif role == "assistant":
            print(f"\n--- Turn {idx+1}/{len(messages)} [assistant] (Generating rewritten response) ---")
            
            chat_messages = [{"role": "system", "content": system_prompt}] + accumulated_history
            
            print("Sending messages to API:")
            for m in chat_messages:
                print(f"  [{m['role']}]: {m['content'][:100]}...")
            
            start = time.time()
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=chat_messages,
                    temperature=0.7,
                    max_tokens=2048,
                    stream=True
                )
                
                print("Response stream: ", end="", flush=True)
                generated_chunks = []
                for chunk in stream:
                    text = chunk.choices[0].delta.content or ""
                    print(text, end="", flush=True)
                    generated_chunks.append(text)
                print()
                
                duration = time.time() - start
                full_response = "".join(generated_chunks)
                print(f"\nCompleted in {duration:.2f}s (generated {len(full_response)} chars).")
                
                accumulated_history.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                print(f"\nError calling API: {e}")
                break

if __name__ == "__main__":
    main()
