#!/bin/sh
# Render the videos and pictures of the website (../docs) with Blender, from the saved results.
#
#   cd hm_ddp && uv run python -m hm_ddp.examples.both TASK...   # if results/ lacks some
#   sh tools/site_media.sh SCENES [NAME ...]
#
# SCENES is a folder for the exported motions. NAME is a run such as g1_squat_mpc, hero_backflip or iterates;
# all by default, which takes about an hour on a laptop GPU. A video that exists is skipped: delete it first
# to render it again. Set BLENDER to the program, or BPY to a Python that has the bpy package.
set -e
scenes=$1
shift
here=tools/blender
[ $# -gt 0 ] || all=1
case " ${all:+iterates} $* " in *" iterates "*) uv run python $here/export_iterates.py "$scenes" ;; esac
runs=$(for n; do [ "$n" = iterates ] || echo "$n"; done)
[ -z "$all$runs" ] || uv run python $here/export_videos.py "$scenes" $runs
if [ -n "$BPY" ]; then
    "$BPY" $here/render_videos.py "$scenes" ../docs/media "$@"
else
    "${BLENDER:-blender}" -b -P $here/render_videos.py -- "$scenes" ../docs/media "$@"
fi
rm -f ../docs/media/iterates.mp4 ../docs/media/iterates.jpg  # the page shows iterate_<i>.jpg
