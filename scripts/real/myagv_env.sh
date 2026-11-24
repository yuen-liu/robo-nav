#!/usr/bin/env bash
# Run robo_nav/real/myagv_env.py inside the `fastlivo` container (ROS Noetic, python 3.8) from the Thor host.
#
#   scripts/real/myagv_env.sh check
#   scripts/real/myagv_env.sh mark --marks /robo-nav/sim_data/real/lab/marks.json HOME S01 G_fridge
#   scripts/real/myagv_env.sh grid --pcd /fastlivo/maps/lab.pcd --out /robo-nav/sim_data/real/lab/grid.npz
#   scripts/real/myagv_env.sh serve --manifest /robo-nav/sim_data/real/lab/trials.json --out /robo-nav/sim_data/real/lab/runs/day3
#
# Paths are container paths: ~/robo-nav is /robo-nav, ~/fastlivo/maps is /fastlivo/maps.
# `serve` refuses to start while anything else can send CMDV / cmd_vel to the Pi (Nav2, cmd_vel_udp_tx.py):
# two senders would fight and defeat the Pi's 0.3 s watchdog.
set -euo pipefail

CONTAINER=${CONTAINER:-fastlivo}
docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true \
    || { echo "container $CONTAINER is not running: cd ~/fastlivo/docker && docker compose up -d" >&2; exit 1; }

if [ "${1:-}" = "serve" ] && ! printf '%s\n' "$@" | grep -qx -- '--fake'; then
    # bracketed patterns so grep never matches itself; host and container process tables both checked
    PAT='[c]md_vel_udp_tx|[c]ontroller_server|[b]t_navigator|[l]ivo_nav2[.]launch|[m]yagv_env[.]py serve'
    busy=$( { ps -eo pid,args; docker exec "$CONTAINER" ps -eo pid,args; } | grep -E "$PAT" || true)
    if [ -n "$busy" ]; then
        echo "refusing to serve: another velocity sender is running (stop it by PID first):" >&2
        echo "$busy" >&2
        exit 1
    fi
fi

TTY=-i
[ -t 0 ] && TTY=-it
exec docker exec $TTY -e PYTHONPATH=/fastlivo/data/py38-deps "$CONTAINER" bash -c \
    'source /opt/ros/noetic/setup.bash && source /fastlivo/catkin_ws/devel/setup.bash && export PYTHONPATH=/fastlivo/data/py38-deps:$PYTHONPATH && exec python3 /robo-nav/robo_nav/real/myagv_env.py "$@"' \
    myagv_env "$@"
