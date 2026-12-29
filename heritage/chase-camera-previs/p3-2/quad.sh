#!/bin/bash
# Four uncut synchronized streams. The lower right is an actual longer lens.
set -eu
ffmpeg -v error -y -threads 2 -i "$1" -threads 2 -i "$2" -threads 2 -i "$3" -threads 2 -i "$4" -filter_complex_threads 3 -filter_complex '[0:v]scale=640:360[a];[1:v]scale=640:360[b];[2:v]scale=640:360[c];[3:v]scale=640:360[d];[a][b][c][d]xstack=inputs=4:layout=0_0|640_0|0_360|640_360[v]' -map '[v]' -an -c:v libx264 -pix_fmt yuv420p -crf 17 -preset veryfast -threads 3 -movflags faststart "$5"
