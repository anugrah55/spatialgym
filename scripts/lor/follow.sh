#!/usr/bin/env bash
# follow.sh RUN_ID REPO : wait for setup/training to end, eval every checkpoint, then mark DONE
while pgrep -f "vm_setup.sh|vm_run.sh" >/dev/null; do sleep 60; done
bash /root/eval_ckpts.sh "$1" "$2" > /root/eval_final.log 2>&1
touch /root/DONE
