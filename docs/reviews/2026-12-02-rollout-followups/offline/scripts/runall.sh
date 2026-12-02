#!/bin/zsh
# 22 offline starts, 4 at a time
cd <scratch>/off248b
export PYTHONPATH=<repo>/src:<repo>/native_mujoco:<repo>/tests/unit:<repo>/web:<repo>
cat starts.txt | xargs -P 4 -L 1 zsh -c '/usr/local/bin/python3 prodloop.py $2 $3 $4 out > out/$4.log 2>&1' _x
echo ALLDONE
