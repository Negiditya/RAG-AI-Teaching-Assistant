import os
import subprocess
files = os.listdir("videos")
os.makedirs("audios", exist_ok=True)

for file in files:
    video_no = file.split("#")[1].split("(")[0]
    video_title = file.split("___S")[0]
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{video_no}_{video_title}.mp3"])


