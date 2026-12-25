#!/bin/bash
# fetch.sh: downloads the public scans of the mug and the bowl (YCB object set, CC BY 4.0, https://www.ycbbenchmarks.com) into scan/. Only needed for compare.py and scanfault.py.
set -e; mkdir -p scan; for o in 024_bowl 025_mug; do for k in 16k 64k; do curl -sSL "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/${o}_google_$k.tgz" | tar xz -C scan; done; done; ls scan/*
