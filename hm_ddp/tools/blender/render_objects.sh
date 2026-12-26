#!/bin/sh
# Render the hammer and cup pictures of the Sharpa hand with Blender: export, render, flatten onto white.
#
#   cd hm_ddp && uv run python tools/paper/objects_data.py DATADIR
#   sh tools/blender/render_objects.sh DATADIR OUTDIR [samples] [hammer] [cup]
#
# Writes OUTDIR/hand_<object>_<0..3>.png (white background, the same crop for the four of an object).
set -e
here=$(cd "$(dirname "$0")" && pwd)
data=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
samples=${3:-128}
shift 3 2>/dev/null || shift $#
objects=${*:-"hammer cup"}
blender=${BLENDER:-blender}

uv run python "$here/export_objects.py" "$data" "$out/scenes" $objects
for o in $objects; do
    pairs=""
    for i in 0 1 2 3; do
        n=hand_${o}_$i
        "$blender" -b -P "$here/render_scene.py" -- "$out/scenes/$n.json" "$out/scenes/${n}_meshes.npz" \
            "$out/${n}_rgba.png" "$samples" 1600 1200 >"$out/$n.blender.log" 2>&1 \
            || { echo "blender failed for $n, see $out/$n.blender.log"; exit 1; }
        pairs="$pairs $out/${n}_rgba.png $out/$n.png"
    done
    uv run python "$here/finish.py" --same $pairs
done
