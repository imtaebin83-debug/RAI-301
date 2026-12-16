from launch import LaunchDescription
from launch.actions import ExecuteProcess
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from custom.team13_models import require_h200
from launch.actions import IncludeLaunchDescription  # noqa: F401
from launch.launch_description_sources import PythonLaunchDescriptionSource  # noqa: F401
from launch_ros.actions import Node  # noqa: F401
from launch_ros.substitutions import FindPackageShare  # noqa: F401


def generate_launch_description() -> LaunchDescription:
    require_h200()
    print('[team13] H200 model connection ready', flush=True)
    localizer = 'custom.m4_localizer_node' if (os.getenv('HAIC_M2_MOVING', '1') != '0' or (os.getenv('HAIC_M4_SINGLE_LOCATION', '1') != '0' and bool(os.getenv('HAIC_VLM_PYTHON')))) else 'custom.localizer_node'
    python = str(Path(os.environ['CONDA_PREFIX']) / 'bin' / 'python') if os.getenv('CONDA_PREFIX') else sys.executable
    return LaunchDescription([
        ExecuteProcess(cmd=[python, '-m', 'custom.g1_sensor_walk'],
            cwd=str(Path(__file__).resolve().parent.parent),
            additional_env={'PYTHONPATH': str(Path(__file__).resolve().parent.parent)+os.pathsep+os.getenv('PYTHONPATH',''),
                            'PYTHONDONTWRITEBYTECODE':'1'}, output='screen'),
        ExecuteProcess(cmd=[str(Path(os.environ['CONDA_PREFIX'])/'bin'/'python') if os.getenv('CONDA_PREFIX') else sys.executable, '-m', localizer],
            cwd=str(Path(__file__).resolve().parent.parent),
            additional_env={'PYTHONPATH': str(Path(__file__).resolve().parent.parent)+os.pathsep+os.getenv('PYTHONPATH',''),
                            'PYTHONDONTWRITEBYTECODE':'1'}, output='screen'),
    ])
