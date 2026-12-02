The **kinematics layer** and the **MuJoCo physics layer** work directly together in a complementary loop.

While kinematics handles purely geometric motion planning without considering forces or mass, MuJoCo resolves physical forward dynamics, motor actuation forces, gravimetric loads, link inertia, and non-penetration contact constraints.

### **How Kinematics and Physics Work Together**

 \+-------------------------------------------------------+  
 |                 Kinematics Layer                      |  
 |  \- Stereo 3D Grounding \-\> Target Pose in SE(3)        |  
 |  \- Elbow-Aware IK \-\> Target Joint Positions (q\_target)|  
 \+---------------------------+---------------------------+  
                             |  Commands (data.ctrl)  
                             v  
 \+-------------------------------------------------------+  
 |                  MuJoCo Physics Layer                 |  
 |  \- Actuator PD Controllers \-\> Motor Torques (tau)     |  
 |  \- Rigid Body Dynamics & Contact Solver (Normal/Friction)  
 |  \- Time Integration (mj\_step) \-\> State (qpos, qvel)   |  
 \+---------------------------+---------------------------+  
                             |  State Feedback (qpos)  
                             v  
               \[ Loop Repeats Every Step \]

#### **1\. Target Generation vs. Dynamic Execution**

* **Kinematics (Geometry Engine):** The stereo grounding and elbow-aware inverse kinematics (IK) algorithms take camera perceptions and calculate desired joint target positions ${q}_{target}$ and target end-effector poses ${T}_{target}\in SE(3)$.

* **MuJoCo (Physics Engine):** Kinematics assumes instant movement to target coordinates without inertia or force limits. MuJoCo accepts target joint angles into its control array (data.ctrl). Its internal motor models act as Proportional-Derivative (PD) position controllers, generating real torque signals $\tau ={k}_{p}({q}_{target}-q)-{k}_{d}\dot{q}$ to physically accelerate arm links while respecting joint limits and motor saturation.

#### **2\. Physical Grasp Mechanics and Friction Solutions**

* Kinematics only places parallel gripper fingertips adjacent to opposing faces of a cube or cylinder.

* When Reachy closes its gripper in MuJoCo, the **convex contact solver** evaluates collision geometries (geoms), calculating normal contact impulses ${f}_{n}$ and frictional forces within Coulomb friction pyramids ${f}_{t}\leq \mu {f}_{n}$.

* Tuning physical parameters in the model—such as surface friction ($\mu$), constraint impedance (solimp), and solver relaxation (solref)—ensures that when Reachy lifts an object, friction holds it securely without bouncing or popping out of the jaws.

#### **3\. State Synchronization (mjModel vs mjData)**

* **mjModel**: Contains constant structural descriptions (link masses, inertias, collision meshes, joint limits).

* **mjData**: Functions as the runtime scratchpad containing current positions (data.qpos), velocities (data.qvel), and applied forces (data.qfrc\_applied).

* Kinematic updates execute forward kinematics calculations using current joint angles read directly from data.qpos, ensuring trajectory planning remains anchored to physical reality.

### **macOS Native Execution Pipeline**

On macOS (Apple Silicon / ARM64), native MuJoCo bindings (import mujoco) execute C-compiled physics routines directly without GIL lock overhead during multi-step integration calls.

The primary integration loop bridges Reachy's Python kinematics pipeline with MuJoCo as follows:

Python  
import mujoco  
import numpy as np

\# Load native macOS MuJoCo model and instantiate runtime data  
model \= mujoco.MjModel.from\_xml\_path("reachy\_scene.xml")  
data \= mujoco.MjData(model)

\# 1\. Read physical joint state from MuJoCo  
current\_qpos \= data.qpos\[:7\]  \# Reachy arm joints

\# 2\. Compute IK using Kinematics pipeline (Elbow-Aware IK)  
q\_target \= solve\_elbow\_aware\_ik(T\_target, current\_qpos)

\# 3\. Pass kinematic goal to MuJoCo actuators  
data.ctrl\[:7\] \= q\_target

\# 4\. Step MuJoCo physics engine forward (e.g., 20 steps @ 1ms \= 20ms physics time)  
mujoco.mj\_step(model, data, nstep=20)

By decoupling target trajectory generation in the kinematics layer from force and contact integration in MuJoCo, the system achieves stable, collision-free grasping performance.

