#!/bin/bash
ssh -t jetson-agx 'tmux new -s vlasweep "~/lw_vla_sweep.sh trt"'
