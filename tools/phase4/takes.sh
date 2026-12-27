#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../reports/phase4/elaevyys"
# All captures are 24 fps with the same camera and timeline samples.
ffmpeg -v error -y -i ennen/testi.mp4 -i otto1/testi.mp4 -i otto2/testi.mp4 -filter_complex "
[0:v]split=2[a][aa]; [1:v]split=2[b][bb]; [2:v]split=2[c][cc];
[a][b][c]hstack=inputs=3,scale=1800:660:flags=lanczos[whole];
[aa]crop=342:318:229:373,scale=600:558:flags=lanczos,pad=600:660:0:56:color=0x141b24,drawtext=text='Aiempi':x=24:y=16:fontsize=23:fontcolor=white[x];
[bb]crop=342:318:229:373,scale=600:558:flags=lanczos,pad=600:660:0:56:color=0x141b24,drawtext=text='Otto 1':x=24:y=16:fontsize=23:fontcolor=0x93eedc[y];
[cc]crop=342:318:229:373,scale=600:558:flags=lanczos,pad=600:660:0:56:color=0x141b24,drawtext=text='Otto 2':x=24:y=16:fontsize=23:fontcolor=0x93eedc[z];
[x][y][z]hstack=inputs=3,drawtext=text='Huulten liike     /     2× hidastus':x=24:y=625:fontsize=21:fontcolor=white,setsar=1,setpts=2*PTS[detail];
[whole][detail]concat=n=2:v=1:a=0,fps=24[out]" -map '[out]' -c:v libx264 -threads 5 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart puhe-ja-hymy.mp4
ffprobe -v error -show_entries stream=codec_name,nb_frames,duration puhe-ja-hymy.mp4
ffmpeg -v error -y -i puhe-ja-hymy.mp4 -vf "select='eq(n,21)+eq(n,74)+eq(n,136)+eq(n,180)',scale=1000:-2,tile=1x4" -frames:v 1 otot.png
