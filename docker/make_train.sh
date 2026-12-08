#!/bin/sh
# Generate the tuning instances inside the container (paths in tuning/train_instances.txt are then
# container paths, /data/...). Expects /data/canad/r??.?.dow and /data/snd_extra (Wang's instances).
#   sh docker/run.sh mktrain 4 4g sh docker/make_train.sh   then   docker logs fnatencio_ssnd_mktrain_cpu4_4
set -e
TRAIN_DIR=/data/instances_train sh tuning/make_train.sh /data/canad /data/snd_extra
