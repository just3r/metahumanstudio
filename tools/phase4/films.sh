#!/bin/bash
set -eu
cd "$(dirname "$0")/../../reports/phase4"
# Equal timestamps and camera positions. Each source row uses the current
# rig, avoiding a comparison with the unrelated legacy centre-only blink.
ffmpeg -v error -y -i eyelids/testi.mp4 -i final/eyetest/testi.mp4 -filter_complex "[0:v]crop=1080:312:0:388,drawbox=x=12:y=10:w=180:h=38:color=0x0f1922:t=fill,drawtext=text='Ennen':fontcolor=white:x=25:y=16:fontsize=21[old];[1:v]split=2[a][b];[a]crop=1080:76:0:0[title];[b]crop=1080:388:0:388,drawbox=x=12:y=10:w=180:h=38:color=0x0f1922:t=fill,drawtext=text='Korjattu':fontcolor=0x92edce:x=25:y=16:fontsize=21[new];[title][old][new]vstack=inputs=3[out]" -map '[out]' -c:v libx264 -threads 5 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart luomet.mp4
ffmpeg -v error -y -i speech-old/testi.mp4 -i final/talk/testi.mp4 -filter_complex "[0:v][1:v]hstack=inputs=2,split=2[a][b];[b]setpts=3*PTS[slow];[a][slow]concat=n=2:v=1:a=0,fps=24[out]" -map '[out]' -c:v libx264 -threads 5 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart puhe.mp4
for clip in luomet puhe; do
  ffprobe -v error -show_entries stream=codec_name,nb_frames,duration "$clip.mp4"
  ffmpeg -loglevel error -ss 1.14 -i "$clip.mp4" -vframes 1 -y "$clip.png"
done
