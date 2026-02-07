from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests


def create_embedding(text_list):
    result = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "mxbai-embed-large", "input": text_list},
    )

    return result.json()["embeddings"]


def inference(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3.2", "prompt": prompt, "stream": False},
    )
    return response.json()["response"]


df = joblib.load("embeddings.joblib")

# taking incomming query and creating it's embedding

incomming_query = input("what is the q : ")
query_embedding = create_embedding([incomming_query])

# using cosine similarity to get the top similar chunks

similarity = cosine_similarity(np.vstack(df["embedding"]), query_embedding).flatten()


max_indexes = similarity.argsort()[::-1][:5]
new_df = df.iloc[max_indexes]
# print(new_df[["title", "id", "number", "text"]])


prompt = f"""I am teaching web development in my Sigma web development course. Here are video subtitle
chunks containing video title, video number, start time in seconds, end time in
seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient = "records")}
--------------------------
"{incomming_query}"
User asked this question related to the video chunks, you have to answer in a human way (don't mention the above format it's just
for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go
to that particular video. If user asks unrelated question tell him that you can only answer
question related to the course   
"""

# to view the exact prompt in a file
# with open("prompt.txt", "w") as f:
#     f.write(prompt)


# getting response from llm

response = inference(prompt)

print(response)

with open("response.txt", "w") as f:
    f.write(response)
