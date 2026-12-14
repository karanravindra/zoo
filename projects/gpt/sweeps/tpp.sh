# Tokens per parameter: how long to train a size. Each cell is a constant-LR trunk to 0.8 of the budget plus a linear cooldown over the
# last 20% (see lr.sh, which runs the cells) at x0.7 of the width rule's LR, for 5, 10, 20 and 40 tokens per parameter at 4 and 6 layers.
# The 6-layer, 20-token cell is the x0.7 cell of the lr.sh bracket (`lr-a64-l6-t20-b2048-x0.7`) and is not run again. Runs are named
# tpp-a64-l<layers>-t<tokens per parameter>-b2048-x0.7, group tpp. DRY=1 prints the commands.
MULT=${MULT:-0.7}
for CELL in 4:5 4:10 4:20 4:40 6:5 6:10 6:40; do
    GROUP=tpp LAYER_LIST=${CELL%:*} TPP=${CELL#*:} MULT_LIST=$MULT bash "$(dirname "$0")/lr.sh"
done
