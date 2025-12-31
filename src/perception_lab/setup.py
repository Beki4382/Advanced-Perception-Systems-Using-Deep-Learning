from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'perception_lab'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'models'), glob('models/*.urdf')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='beckydlb',
    maintainer_email='beckydlb@example.com',
    description='Lab2: Advanced Perception Systems Using Deep Learning',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolo_detector = perception_lab.yolo_detector:main',
            'maskrcnn_segmenter = perception_lab.maskrcnn_segmenter:main',
            'sensor_preprocessor = perception_lab.sensor_preprocessor:main',
        ],
    },
)

