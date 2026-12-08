//! Parameterized Reusable 7-DoF Franka Emika Panda MJCF Builder.
//!
//! Generates arbitrarily prefixed Panda arms (`left_`, `right_`, etc.) with shared mesh assets,
//! wrist RGB-D cameras, parallel-jaw tendons, motor actuators, and self-collision exclusions.

/// Shared Franka Panda materials and compiled OBJ/STL meshes (emitted once in `<asset>`).
pub fn panda_shared_assets_xml() -> &'static str {
    r#"    <material class="panda" name="white" rgba="0.96 0.96 0.97 1"/>
    <material class="panda" name="off_white" rgba="0.88 0.90 0.92 1"/>
    <material class="panda" name="black" rgba="0.18 0.19 0.22 1"/>
    <material class="panda" name="green" rgba="0.10 0.85 0.22 1"/>
    <material class="panda" name="light_blue" rgba="0.04 0.54 0.78 1"/>

    <mesh name="link0_c" file="link0.stl"/>
    <mesh name="link1_c" file="link1.stl"/>
    <mesh name="link2_c" file="link2.stl"/>
    <mesh name="link3_c" file="link3.stl"/>
    <mesh name="link4_c" file="link4.stl"/>
    <mesh name="link5_c0" file="link5_collision_0.obj"/>
    <mesh name="link5_c1" file="link5_collision_1.obj"/>
    <mesh name="link5_c2" file="link5_collision_2.obj"/>
    <mesh name="link6_c" file="link6.stl"/>
    <mesh name="link7_c" file="link7.stl"/>
    <mesh name="hand_c" file="hand.stl"/>

    <mesh file="link0_0.obj"/><mesh file="link0_1.obj"/><mesh file="link0_2.obj"/>
    <mesh file="link0_3.obj"/><mesh file="link0_4.obj"/><mesh file="link0_5.obj"/>
    <mesh file="link0_7.obj"/><mesh file="link0_8.obj"/><mesh file="link0_9.obj"/>
    <mesh file="link0_10.obj"/><mesh file="link0_11.obj"/>
    <mesh file="link1.obj"/><mesh file="link2.obj"/>
    <mesh file="link3_0.obj"/><mesh file="link3_1.obj"/><mesh file="link3_2.obj"/><mesh file="link3_3.obj"/>
    <mesh file="link4_0.obj"/><mesh file="link4_1.obj"/><mesh file="link4_2.obj"/><mesh file="link4_3.obj"/>
    <mesh file="link5_0.obj"/><mesh file="link5_1.obj"/><mesh file="link5_2.obj"/>
    <mesh file="link6_0.obj"/><mesh file="link6_1.obj"/><mesh file="link6_2.obj"/><mesh file="link6_3.obj"/>
    <mesh file="link6_4.obj"/><mesh file="link6_5.obj"/><mesh file="link6_6.obj"/><mesh file="link6_7.obj"/>
    <mesh file="link6_8.obj"/><mesh file="link6_9.obj"/><mesh file="link6_10.obj"/><mesh file="link6_11.obj"/>
    <mesh file="link6_12.obj"/><mesh file="link6_13.obj"/><mesh file="link6_14.obj"/><mesh file="link6_15.obj"/>
    <mesh file="link6_16.obj"/>
    <mesh file="link7_0.obj"/><mesh file="link7_1.obj"/><mesh file="link7_2.obj"/><mesh file="link7_3.obj"/>
    <mesh file="link7_4.obj"/><mesh file="link7_5.obj"/><mesh file="link7_6.obj"/><mesh file="link7_7.obj"/>
    <mesh file="hand_0.obj"/><mesh file="hand_1.obj"/><mesh file="hand_2.obj"/><mesh file="hand_3.obj"/>
    <mesh file="hand_4.obj"/>
    <mesh file="finger_0.obj"/><mesh file="finger_1.obj"/>"#
}

/// Shared Panda `<default>` classes (emitted once in `<default>`).
pub fn panda_defaults_xml() -> &'static str {
    r#"    <default class="panda">
      <material specular="0.4" shininess="0.25"/>
      <joint armature="0.02" damping="0.0" axis="0 0 1" range="-2.8973 2.8973"/>
      <default class="panda/visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="panda/collision">
        <geom type="mesh" contype="2" conaffinity="2" group="3"/>
      </default>
      <default class="finger">
        <joint axis="0 1 0" type="slide" range="0 0.04" armature="0.01" damping="1.6"
               solreflimit="0.003 1" solimplimit="0.95 0.99 0.001"/>
      </default>
    </default>"#
}

/// Generates one complete 7-DoF Panda arm + gripper + wrist camera at `base_pos`.
pub fn panda_arm_body_xml(prefix: &str, base_pos: [f64; 3]) -> String {
    let p = prefix;
    format!(
        r#"    <!-- 7-DoF Franka Panda ({p}arm) -->
    <body name="{p}link0" pos="{bx:.4} {by:.4} {bz:.4}" childclass="panda">
      <inertial mass="0.629769" pos="-0.041018 -0.00014 0.049974"
                fullinertia="0.00315 0.00388 0.004285 8.2904e-7 0.00015 8.2299e-6"/>
      <geom mesh="link0_0" material="off_white" class="panda/visual"/>
      <geom mesh="link0_1" material="black" class="panda/visual"/>
      <geom mesh="link0_2" material="off_white" class="panda/visual"/>
      <geom mesh="link0_3" material="black" class="panda/visual"/>
      <geom mesh="link0_4" material="off_white" class="panda/visual"/>
      <geom mesh="link0_5" material="black" class="panda/visual"/>
      <geom mesh="link0_7" material="white" class="panda/visual"/>
      <geom mesh="link0_8" material="white" class="panda/visual"/>
      <geom mesh="link0_9" material="black" class="panda/visual"/>
      <geom mesh="link0_10" material="off_white" class="panda/visual"/>
      <geom mesh="link0_11" material="white" class="panda/visual"/>
      <geom mesh="link0_c" class="panda/collision"/>
      <body name="{p}link1" pos="0 0 0.333">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762"
                  fullinertia="0.70337 0.70661 0.009117 -0.000139 0.006772 0.019169"/>
        <joint name="{p}joint1"/>
        <geom material="white" mesh="link1" class="panda/visual"/>
        <geom mesh="link1_c" class="panda/collision"/>
        <body name="{p}link2" quat="1 -1 0 0">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495"
                    fullinertia="0.007962 0.02811 0.025995 -0.003925 0.010254 0.000704"/>
          <joint name="{p}joint2" range="-1.7628 1.7628"/>
          <geom material="white" mesh="link2" class="panda/visual"/>
          <geom mesh="link2_c" class="panda/collision"/>
          <body name="{p}link3" pos="0 -0.316 0" quat="1 1 0 0">
            <joint name="{p}joint3"/>
            <inertial mass="3.228604" pos="0.027518 0.039252 -0.066502"
                      fullinertia="0.037242 0.036155 0.01083 -0.004761 -0.011396 -0.012805"/>
            <geom mesh="link3_0" material="white" class="panda/visual"/>
            <geom mesh="link3_1" material="white" class="panda/visual"/>
            <geom mesh="link3_2" material="white" class="panda/visual"/>
            <geom mesh="link3_3" material="black" class="panda/visual"/>
            <geom mesh="link3_c" class="panda/collision"/>
            <body name="{p}link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="3.587895" pos="-0.05317 0.104419 0.027454"
                        fullinertia="0.025853 0.019552 0.028323 0.007796 -0.001332 0.008641"/>
              <joint name="{p}joint4" range="-3.0718 -0.0698"/>
              <geom mesh="link4_0" material="white" class="panda/visual"/>
              <geom mesh="link4_1" material="white" class="panda/visual"/>
              <geom mesh="link4_2" material="black" class="panda/visual"/>
              <geom mesh="link4_3" material="white" class="panda/visual"/>
              <geom mesh="link4_c" class="panda/collision"/>
              <body name="{p}link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.225946" pos="-0.011953 0.041065 -0.038437"
                          fullinertia="0.035549 0.029474 0.008627 -0.002117 -0.004037 0.000229"/>
                <joint name="{p}joint5"/>
                <geom mesh="link5_0" material="black" class="panda/visual"/>
                <geom mesh="link5_1" material="white" class="panda/visual"/>
                <geom mesh="link5_2" material="white" class="panda/visual"/>
                <geom mesh="link5_c0" class="panda/collision"/>
                <geom mesh="link5_c1" class="panda/collision"/>
                <geom mesh="link5_c2" class="panda/collision"/>
                <body name="{p}link6" quat="1 1 0 0">
                  <inertial mass="1.666555" pos="0.060149 -0.014117 -0.010517"
                            fullinertia="0.001964 0.004354 0.005433 0.000109 -0.001158 0.000341"/>
                  <joint name="{p}joint6" range="-0.0175 3.7525"/>
                  <geom mesh="link6_0" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_1" material="white" class="panda/visual"/>
                  <geom mesh="link6_2" material="black" class="panda/visual"/>
                  <geom mesh="link6_3" material="white" class="panda/visual"/>
                  <geom mesh="link6_4" material="white" class="panda/visual"/>
                  <geom mesh="link6_5" material="white" class="panda/visual"/>
                  <geom mesh="link6_6" material="white" class="panda/visual"/>
                  <geom mesh="link6_7" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_8" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_9" material="black" class="panda/visual"/>
                  <geom mesh="link6_10" material="black" class="panda/visual"/>
                  <geom mesh="link6_11" material="white" class="panda/visual"/>
                  <geom mesh="link6_12" material="green" class="panda/visual"/>
                  <geom mesh="link6_13" material="white" class="panda/visual"/>
                  <geom mesh="link6_14" material="black" class="panda/visual"/>
                  <geom mesh="link6_15" material="black" class="panda/visual"/>
                  <geom mesh="link6_16" material="white" class="panda/visual"/>
                  <geom mesh="link6_c" class="panda/collision"/>
                  <body name="{p}link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="0.735522" pos="0.010517 -0.004252 0.061597"
                              fullinertia="0.012516 0.010027 0.004815 -0.000428 -0.001196 -0.000741"/>
                    <joint name="{p}joint7"/>
                    <geom mesh="link7_0" material="white" class="panda/visual"/>
                    <geom mesh="link7_1" material="black" class="panda/visual"/>
                    <geom mesh="link7_2" material="black" class="panda/visual"/>
                    <geom mesh="link7_3" material="black" class="panda/visual"/>
                    <geom mesh="link7_4" material="black" class="panda/visual"/>
                    <geom mesh="link7_5" material="black" class="panda/visual"/>
                    <geom mesh="link7_6" material="black" class="panda/visual"/>
                    <geom mesh="link7_7" material="white" class="panda/visual"/>
                    <geom mesh="link7_c" class="panda/collision"/>
                    <body name="{p}hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">
                      <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                      <geom mesh="hand_0" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_1" material="black" class="panda/visual"/>
                      <geom mesh="hand_2" material="black" class="panda/visual"/>
                      <geom mesh="hand_3" material="white" class="panda/visual"/>
                      <geom mesh="hand_4" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_c" class="panda/collision"/>
                      <site name="{p}ee_tip" pos="0 0 0.103" size="0.005" rgba="0.2 0.8 1 0.35"/>
                      <camera name="{p}wrist_cam" pos="0.048 0 0.020" mode="fixed" fovy="58" xyaxes="0 1 0 0.96 0 -0.28"/>
                      <body name="{p}left_finger" pos="0 0 0.0584">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="{p}finger_joint1" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="{p}left_finger_pad" type="box" size="0.013 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="3.2 0.08 0.02" rgba="0.20 0.22 0.26 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                      <body name="{p}right_finger" pos="0 0 0.0584" quat="0 0 0 1">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="{p}finger_joint2" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="{p}right_finger_pad" type="box" size="0.013 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="3.2 0.08 0.02" rgba="0.20 0.22 0.26 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"#,
        p = p,
        bx = base_pos[0],
        by = base_pos[1],
        bz = base_pos[2],
    )
}

pub fn panda_arm_tendon_xml(prefix: &str) -> String {
    format!(
        r#"    <fixed name="{p}split">
      <joint joint="{p}finger_joint1" coef="0.5"/>
      <joint joint="{p}finger_joint2" coef="0.5"/>
    </fixed>"#,
        p = prefix
    )
}

pub fn panda_arm_equality_xml(prefix: &str) -> String {
    format!(
        r#"    <joint joint1="{p}finger_joint1" joint2="{p}finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>"#,
        p = prefix
    )
}

pub fn panda_arm_actuators_xml(prefix: &str) -> String {
    format!(
        r#"    <motor name="{p}tau1" joint="{p}joint1" ctrlrange="-87 87"/>
    <motor name="{p}tau2" joint="{p}joint2" ctrlrange="-87 87"/>
    <motor name="{p}tau3" joint="{p}joint3" ctrlrange="-87 87"/>
    <motor name="{p}tau4" joint="{p}joint4" ctrlrange="-87 87"/>
    <motor name="{p}tau5" joint="{p}joint5" ctrlrange="-12 12"/>
    <motor name="{p}tau6" joint="{p}joint6" ctrlrange="-12 12"/>
    <motor name="{p}tau7" joint="{p}joint7" ctrlrange="-12 12"/>
    <position name="{p}gripper_act" tendon="{p}split" kp="2800" kv="70" ctrlrange="0 0.04" forcerange="-160 160"/>"#,
        p = prefix
    )
}

pub fn panda_arm_contacts_xml(prefix: &str) -> String {
    format!(
        r#"    <exclude body1="{p}link0" body2="{p}link1"/>
    <exclude body1="{p}hand" body2="{p}left_finger"/>
    <exclude body1="{p}hand" body2="{p}right_finger"/>
    <exclude body1="{p}left_finger" body2="{p}right_finger"/>"#,
        p = prefix
    )
}

/// Generates the Holonomic Mobile Bimanual Home Assistant Robot ("Valet"):
/// - 3-DoF holonomic wheeled chassis (`valet_x`, `valet_y`, `valet_yaw`) riding on studio floor `z = -0.82 m`
/// - 1-DoF telescoping torso column (`valet_lift` 0..0.30 m: reaches BOTH bed `z = -0.26 m` & kitchen `z = 0.00 m`!)
/// - Head RGB-D camera (`valet_head_cam`) + LiDAR puck + glowing cyan status LED ring
/// - Two full 7-DoF Franka Panda arms (`mob_left_`, `mob_right_`) mounted on the torso shoulders!
pub fn mobile_bimanual_valet_xml() -> String {
    let mob_left = panda_arm_body_xml("mob_left_", [0.12, 0.26, 0.0]);
    let mob_right = panda_arm_body_xml("mob_right_", [0.12, -0.26, 0.0]);
    format!(
        r#"    <!-- =================== MOBILE BIMANUAL ROBOT ("VALET") =================== -->
    <body name="valet_chassis" pos="0 0 -0.82" gravcomp="1">
      <inertial pos="0 0 0.14" mass="46.0" diaginertia="2.2 2.2 2.6"/>
      <joint name="valet_x" type="slide" axis="1 0 0" range="-3.05 0.10" damping="28.0" armature="1.2"/>
      <joint name="valet_y" type="slide" axis="0 1 0" range="-1.65 1.65" damping="28.0" armature="1.2"/>
      <joint name="valet_yaw" type="hinge" axis="0 0 1" range="-6.2832 6.2832" damping="12.0" armature="0.6"/>
      <!-- Sleek Matte-Titanium Mobile Chassis + Lower Bumper + Glowing Status Ring -->
      <geom name="valet_base_col" type="cylinder" pos="0 0 0.12" size="0.24 0.10"
            rgba="0.22 0.25 0.29 1" contype="0" conaffinity="0" group="3"/>
      <geom name="valet_base_body" type="box" pos="0 0 0.12" size="0.24 0.22 0.085"
            rgba="0.22 0.25 0.29 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_base_top_deck" type="box" pos="0 0 0.21" size="0.22 0.20 0.012"
            rgba="0.78 0.81 0.85 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_led_ring" type="box" pos="0.242 0 0.12" size="0.008 0.18 0.016"
            rgba="0.12 0.88 0.82 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_lidar_puck" type="cylinder" pos="0.18 0 0.245" size="0.042 0.025"
            rgba="0.12 0.14 0.17 1" contype="0" conaffinity="0" group="2"/>
      <!-- 4 Mecanum / Omni Drive Wheels -->
      <geom name="valet_wheel_fl" type="cylinder" pos="0.15 0.23 0.065" quat="0.7071 0.7071 0 0" size="0.065 0.024"
            rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_wheel_fr" type="cylinder" pos="0.15 -0.23 0.065" quat="0.7071 0.7071 0 0" size="0.065 0.024"
            rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_wheel_bl" type="cylinder" pos="-0.15 0.23 0.065" quat="0.7071 0.7071 0 0" size="0.065 0.024"
            rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0" group="2"/>
      <geom name="valet_wheel_br" type="cylinder" pos="-0.15 -0.23 0.065" quat="0.7071 0.7071 0 0" size="0.065 0.024"
            rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0" group="2"/>
      <!-- Lower Spine Pedestal -->
      <geom name="valet_spine_lower" type="box" pos="-0.02 0 0.40" size="0.075 0.085 0.19"
            rgba="0.28 0.31 0.36 1" contype="0" conaffinity="0" group="2"/>

      <!-- Telescoping Upper Torso (lift=0 -> z=-0.26m bed height; lift=0.26 -> z=0.00m kitchen counter!) -->
      <body name="valet_torso" pos="0 0 0.56" gravcomp="1">
        <inertial pos="0 0 -0.06" mass="14.0" diaginertia="0.45 0.45 0.25"/>
        <joint name="valet_lift" type="slide" axis="0 0 1" range="0.0 0.30" damping="35.0" armature="0.8"/>
        <geom name="valet_spine_upper" type="box" pos="-0.02 0 -0.12" size="0.062 0.072 0.18"
              rgba="0.84 0.87 0.90 1" contype="0" conaffinity="0" group="2"/>
        <!-- Dual-Arm Shoulder Mounting Crossbar -->
        <geom name="valet_shoulder_bar" type="box" pos="0.06 0 -0.02" size="0.095 0.32 0.032"
              rgba="0.24 0.27 0.32 1" contype="0" conaffinity="0" group="2"/>
        <!-- Head Mast & Stereo RGB-D Vision Head -->
        <geom name="valet_neck" type="cylinder" pos="-0.02 0 0.20" size="0.032 0.18"
              rgba="0.82 0.85 0.89 1" contype="0" conaffinity="0" group="2"/>
        <geom name="valet_head" type="box" pos="0.03 0 0.39" size="0.075 0.095 0.052"
              rgba="0.93 0.94 0.96 1" contype="0" conaffinity="0" group="2"/>
        <geom name="valet_visor" type="box" pos="0.106 0 0.39" size="0.008 0.078 0.030"
              rgba="0.08 0.12 0.18 1" contype="0" conaffinity="0" group="2"/>
        <geom name="valet_eye_led" type="box" pos="0.114 0 0.39" size="0.003 0.056 0.008"
              rgba="0.14 0.92 0.86 1" contype="0" conaffinity="0" group="2"/>
        <camera name="valet_head_cam" pos="0.14 0 0.38" mode="fixed" fovy="58" xyaxes="0 -1 0 -0.58 0 0.81"/>

{mob_left}

{mob_right}
      </body>
    </body>"#
    )
}

pub fn valet_base_actuators_xml() -> &'static str {
    r#"    <position name="valet_x_act" joint="valet_x" kp="6400" kv="950" ctrlrange="-3.05 0.10" forcerange="-1400 1400"/>
    <position name="valet_y_act" joint="valet_y" kp="6400" kv="950" ctrlrange="-1.65 1.65" forcerange="-1400 1400"/>
    <position name="valet_yaw_act" joint="valet_yaw" kp="2200" kv="280" ctrlrange="-6.2832 6.2832" forcerange="-600 600"/>
    <position name="valet_lift_act" joint="valet_lift" kp="24000" kv="1200" ctrlrange="-0.05 0.35" forcerange="-3600 3600"/>"#
}

pub fn valet_contacts_xml() -> &'static str {
    r#"    <exclude body1="valet_chassis" body2="valet_torso"/>
    <exclude body1="valet_torso" body2="mob_left_link0"/>
    <exclude body1="valet_torso" body2="mob_right_link0"/>
    <exclude body1="valet_torso" body2="mob_left_link1"/>
    <exclude body1="valet_torso" body2="mob_right_link1"/>"#
}
