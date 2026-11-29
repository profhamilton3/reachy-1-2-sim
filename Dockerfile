# Reachy 1.2 Simulator Docker Image
# Target: linux/arm64 (Apple Silicon, native) or linux/amd64 (#235).  The platform is chosen by
# the build (docker-compose.yml `platform:` from REACHY_SIM_PLATFORM, or `docker build
# --platform`); the base below is one multi-arch index, so both builds start from the same
# ROS 2 Foxy image, and requirements.container.lock pins the same pip versions on both.
# No step is platform-specific today.
# ROS 2: Foxy on Ubuntu 20.04
# Ports: 8888 (JupyterLab), 6080 (RViz2 via noVNC), 50051 (gRPC)

# ros:foxy (foxy-ros-base, Ubuntu 20.04 focal), the multi-arch index as of 2026-11-29: it holds
# linux/amd64 sha256:078ac8ea... and linux/arm64/v8 manifests.
FROM ros:foxy@sha256:34fbe32f5b1cd3eb25f6becaaa1d293bad754d64c31d96e638e4b30ed82f9f8e

ENV DEBIAN_FRONTEND=noninteractive \
    DISPLAY=:1 \
    ROS_DISTRO=foxy \
    REACHY_WS=/opt/reachy_ws

# ── System packages ────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Python
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    # ROS 2 visualization
    ros-foxy-rviz2 \
    ros-foxy-robot-state-publisher \
    ros-foxy-joint-state-publisher \
    ros-foxy-joint-state-publisher-gui \
    ros-foxy-xacro \
    # Virtual display stack
    xvfb \
    fluxbox \
    x11vnc \
    websockify \
    # Process supervisor
    supervisor \
    # Utilities
    git \
    wget \
    curl \
    net-tools \
    imagemagick \
    && rm -rf /var/lib/apt/lists/*

# Pinned external repository revisions — update via R12-001 process.
ARG NOVNC_SHA=7c36fabe599e053c5a81e98e091ac636f6c1e174
ARG SDK_SERVER_SHA=42a372745505eb28ad160ab901d9a3f260569e41
ARG REACHY_DESCRIPTION_SHA=d532bb7880c2c113be2cb42b8f855af614edcda2

# ── noVNC (web VNC client) ─────────────────────────────────────────────────────
RUN git clone https://github.com/novnc/noVNC /opt/novnc \
    && git -C /opt/novnc checkout ${NOVNC_SHA} \
    && ln -sf /opt/novnc/vnc.html /opt/novnc/index.html

# ── Python packages ────────────────────────────────────────────────────────────
COPY requirements.txt /tmp/requirements.txt
COPY requirements.container.lock /tmp/requirements.container.lock
# Platform-specific (#235), arm64 only, two reasons:
#  1. Ubuntu 20.04's pip 20.0.2 cannot read the PEP 600 `manylinux_2_2x_aarch64` tags that the
#     aarch64 wheels of pyzmq 27.1.0 and grpcio 1.70.0 carry, so it falls back to source builds
#     (pyzmq's fails; grpcio's takes ~10 min).  pip 24.3.1 (the last series for Python 3.8) reads them.
#  2. The locked set is not dependency-consistent: mobile-base-sdk 1.0.2 (pulled in by
#     reachy-sdk-api) asks grpcio<=1.62.2, and the amd64 image has grpcio 1.70.0 because pip 20's
#     legacy resolver did not enforce it.  pip 24's resolver refuses that set, so arm64 installs
#     the lock itself, exactly and without dependency resolution (`--no-deps`); every requirement
#     is in it (tests/unit/test_container_build_config.py).  `--ignore-installed` installs into
#     /usr/local beside the apt copies (PyYAML 5.3.1 is a distutils install pip 24 cannot remove),
#     which is the layout Debian's pip 20 produced on amd64.
# `python3 -m pip`, not `pip3`: the shell caches /usr/bin/pip3 (the old pip) after the first call.
# amd64 keeps the distro pip and the install it was built and tested with.
RUN if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        python3 -m pip install --no-cache-dir "pip==24.3.1" && \
        python3 -m pip install --no-cache-dir --no-deps --ignore-installed -r /tmp/requirements.container.lock; \
    else \
        pip3 install --no-cache-dir -c /tmp/requirements.container.lock -r /tmp/requirements.txt; \
    fi

# ── ROS 2 workspace: SDK server + Reachy 1.2 (2021) URDF description ──────────
# reachy_description (underscore) is the public Foxy package with reachy.URDF
# and all .dae meshes. Earlier attempts used reachy-description (hyphen) — wrong.
RUN mkdir -p ${REACHY_WS}/src && \
    cd ${REACHY_WS}/src && \
    git clone https://github.com/pollen-robotics/reachy_sdk_server_2021.git && \
    git -C reachy_sdk_server_2021 checkout ${SDK_SERVER_SHA} && \
    git clone https://github.com/pollen-robotics/reachy_description.git && \
    git -C reachy_description checkout ${REACHY_DESCRIPTION_SHA}

RUN . /opt/ros/${ROS_DISTRO}/setup.sh && \
    rosdep update --rosdistro ${ROS_DISTRO} && \
    rosdep install --from-paths ${REACHY_WS}/src --ignore-src -r -y \
        --skip-keys "gazebo gazebo11 rviz" && \
    cd ${REACHY_WS} && \
    colcon build --symlink-install && \
    echo "source ${REACHY_WS}/install/setup.bash" >> /etc/bash.bashrc

# ── Fake gRPC server + ROS joint state bridge ─────────────────────────────────
COPY fake_reachy_server.py /opt/fake_reachy_server.py
COPY reset_watcher.py /opt/reset_watcher.py
COPY kinematic_backend.py /opt/kinematic_backend.py
COPY mujoco_remote_backend.py /opt/mujoco_remote_backend.py
COPY joint_state_bridge.py /opt/joint_state_bridge.py

# ── Notebooks ──────────────────────────────────────────────────────────────────
COPY notebooks/ /notebooks/

# ── RViz2 config ───────────────────────────────────────────────────────────────
COPY rviz/ /opt/rviz_config/

# ── Scripts and scenes ─────────────────────────────────────────────────────────
COPY scripts/ /opt/scripts/
COPY src/ /opt/src/
COPY scenes/ /opt/scenes/
COPY ros/ /opt/ros_nodes/
COPY scene_loader.py /opt/scene_loader.py
# The shared scene-inheritance resolver.  scene_loader.py imports it to follow
# `extends:`, and ros/scene_marker_publisher.py loads scenes through that — so
# without this file an inherited scene draws its own objects in RViz with no
# board under them.  Copied beside scene_loader rather than reimplemented: two
# copies of the merge rules that could drift would mean one scene file
# compiling to two different worlds depending which side loaded it.
COPY native_mujoco/scene_io.py /opt/scene_io.py
# The camera page's scene-control panel serves /scene from this, so the panel
# and the physics read the SAME cell geometry and the same measured reachability
# tags.  Hardcoding a grid in the page would be a second source of truth that
# drifts the first time the board moves.  Its mujoco import is optional; only
# the pure geometry half is used here.
COPY native_mujoco/placement.py /opt/placement.py
# The disposition consumer (#216, web/panel_disposition.py): the vendored contract, the spec files it grades
# against, the strict spec reader and grader, the twin/outcome module and the read-only truth builder.  All pure
# Python 3.8, no new wheel.  The spec files stay in a directory beside disposition_grade.py: a decision names its
# spec by the SHA-256 of these exact bytes.
COPY native_mujoco/disposition_contract.py /opt/disposition_contract.py
COPY native_mujoco/disposition_grade.py /opt/disposition_grade.py
COPY native_mujoco/disposition_twin.py /opt/disposition_twin.py
COPY native_mujoco/truth_export.py /opt/truth_export.py
COPY native_mujoco/disposition_spec/ /opt/disposition_spec/
COPY camera_fixture.py /opt/camera_fixture.py
COPY web/ /opt/web/

# ── Artifact output dir (collect_environment.py writes here) ───────────────────
RUN mkdir -p /opt/artifacts

# ── supervisord config ─────────────────────────────────────────────────────────
COPY supervisord.conf /etc/supervisor/conf.d/reachy.conf

# ── Entrypoint ─────────────────────────────────────────────────────────────────
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# JupyterLab
EXPOSE 8888
# noVNC → RViz2
EXPOSE 6080
# Reachy SDK gRPC server
EXPOSE 50051
# Stereo camera browser preview
EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
