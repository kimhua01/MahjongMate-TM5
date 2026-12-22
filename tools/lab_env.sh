# Terminal setup for terminals 2 and 4 on the lab PC (bash). Use it with:
#     source lab_env.sh
# These are the lines that made `ros2 run send_script ...` work on 11/23
# (data/lab_1123/report.txt). It only sets paths; nothing moves.
source ~/colcon_ws/install/setup.bash
source ~/workspace2/team14_ws/install/local_setup.bash
export AMENT_PREFIX_PATH="$HOME/workspace2/team14_ws/install/send_script:$AMENT_PREFIX_PATH"
export PYTHONPATH="$HOME/workspace2/team14_ws/src/send_script${PYTHONPATH:+:$PYTHONPATH}"
cd "$(dirname "${BASH_SOURCE[0]}")"
echo "folder: $(pwd)"
ros2 pkg prefix send_script
python3 -c 'import send_script.send_script as m; print("send_script OK:", m.__file__)'
