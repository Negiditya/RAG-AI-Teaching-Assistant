import requests
import json
import os
import pandas as pd
import joblib




def create_embedding(text_list):
    result = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "mxbai-embed-large", "input": text_list},
    )

    return result.json()["embeddings"]


jsons = os.listdir("new_jsons") # List all the jsons 

my_dict = []
chunk_id = 0


for json_file in jsons:
    with open(f"new_jsons/{json_file}") as f:
        content = json.load(f)
        print(f"creating embeddings for {json_file}")
        embeddings = create_embedding([chunk["text"] for chunk in content["chunks"]])
        for i, chunk in enumerate(content["chunks"]):

            chunk["embedding"] = embeddings[i]
            chunk["id"] = chunk_id
            chunk_id += 1
            my_dict.append(chunk)
          


df = pd.DataFrame(my_dict)



# save this dataframe

joblib.dump(df, "embeddings.joblib")




# this is how cosine similarity works

# def cosine(a, b):
#     similarity = []
#     for embed in a:
#         dot, mag_a, mag_b = 0, 0, 0

#         for i, val in enumerate(embed):
#             dot += val * b[i]
#             mag_a += val**2
#             mag_b += b[i] ** 2

#         similarity.append(dot / ((mag_a**0.5) * (mag_b**0.5)))
#     return similarity

# print("this is custom similarity")
# print(cosine(np.vstack(df["embedding"]), query_embedding[0]))
