import whisper
import os
import json

audios = os.listdir("audios")
model = whisper.load_model("large-v2")
os.makedirs("jsons", exist_ok=True)


for audio in audios:
    if "_" in audio:
        number = audio.split("_")[0]
        title = audio.split("_", 1)[1][:-4]
        result = model.transcribe(f"audios/{audio}", task="translate", language="hi")
        # result = model.transcribe(f"audios/sample.mp3", task="translate", language="hi")

        chunks = []
        for segment in result["segments"]:
            chunk = {
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            }
            chunks.append(chunk)

        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata, f)
