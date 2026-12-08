//! Reusable Articulated Kitchen Appliances:
//! 2-Burner Induction Range + Dual Rotary Knobs, Countertop Microwave, Mini-Fridge,
//! Sliding Tea Drawer (with Matcha Block), Hinged Spice Cabinet, and Working Sink Faucet.

use crate::scene::config::KitchenConfig;

pub fn appliances_xml(cfg: &KitchenConfig) -> String {
    let dyaw = cfg.drawer_yaw_deg.to_radians();
    let dqw = (0.5 * dyaw).cos();
    let dqz = (0.5 * dyaw).sin();
    let gem_lx = 0.0;
    let gem_ly = 0.006;
    let gem_wx = cfg.drawer_xy[0] + dyaw.cos() * gem_lx - dyaw.sin() * gem_ly;
    let gem_wy = cfg.drawer_xy[1] + dyaw.sin() * gem_lx + dyaw.cos() * gem_ly;

    let b1_lx = cfg.burner1_xy[0] - cfg.stove_xy[0];
    let b1_ly = cfg.burner1_xy[1] - cfg.stove_xy[1];
    let b2_lx = cfg.burner2_xy[0] - cfg.stove_xy[0];
    let b2_ly = cfg.burner2_xy[1] - cfg.stove_xy[1];

    format!(
        r#"    <!-- =================== 2-BURNER INDUCTION RANGE & DUAL KNOBS =================== -->
    <body name="induction_stove" pos="{sx:.4} {sy:.4} 0.0">
      <geom name="stove_glass_plate" type="box" pos="0 0 0.004" size="0.145 0.165 0.004"
            friction="0.65 0.04 0.01" condim="4" rgba="0.07 0.08 0.10 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="stove_trim_frame" type="box" pos="0 0 0.002" size="0.151 0.171 0.002"
            contype="0" conaffinity="0" rgba="0.72 0.75 0.79 1.0" group="2"/>
      <!-- Primary Front Burner (under kettle) -->
      <geom name="stove_burner_coil" type="cylinder" pos="{b1x:.4} {b1y:.4} 0.0082" size="0.056 0.0005"
            rgba="0.22 0.11 0.11 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="stove_burner_inner" type="cylinder" pos="{b1x:.4} {b1y:.4} 0.0084" size="0.032 0.0005"
            rgba="0.10 0.10 0.12 1.0" contype="0" conaffinity="0" group="2"/>
      <!-- Secondary Rear Simmer Burner -->
      <geom name="stove_burner2_coil" type="cylinder" pos="{b2x:.4} {b2y:.4} 0.0082" size="0.048 0.0005"
            rgba="0.20 0.11 0.11 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="stove_burner2_inner" type="cylinder" pos="{b2x:.4} {b2y:.4} 0.0084" size="0.026 0.0005"
            rgba="0.10 0.10 0.12 1.0" contype="0" conaffinity="0" group="2"/>
    </body>

    <!-- Primary Rotary Induction Knob 1 (twist >= 45 deg to boil kettle!) -->
    <body name="stove_knob_base" pos="{k1x:.4} {k1y:.4} 0.0">
      <geom name="stove_knob_housing" type="cylinder" pos="0 0 0.012" size="0.024 0.012"
            rgba="0.18 0.19 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <body name="stove_knob" pos="0 0 0.024">
        <joint name="stove_knob_joint" type="hinge" axis="0 0 1" range="0.0 2.40"
               damping="0.45" frictionloss="0.08" armature="0.008"/>
        <inertial pos="0 0 0.014" mass="0.12" diaginertia="0.00008 0.00008 0.00010"/>
        <geom name="stove_knob_dial" type="cylinder" pos="0 0 0.009" size="0.019 0.009"
              rgba="0.82 0.84 0.88 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="stove_knob_fin" type="box" pos="0 0 0.030" size="0.023 0.007 0.014"
              friction="2.6 0.06 0.01" condim="4" rgba="0.92 0.24 0.16 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- Secondary Rotary Induction Knob 2 -->
    <body name="stove_knob2_base" pos="{k2x:.4} {k2y:.4} 0.0">
      <geom name="stove_knob2_housing" type="cylinder" pos="0 0 0.012" size="0.022 0.012"
            rgba="0.18 0.19 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <body name="stove_knob2" pos="0 0 0.024">
        <joint name="stove_knob2_joint" type="hinge" axis="0 0 1" range="0.0 2.40"
               damping="0.45" frictionloss="0.08" armature="0.008"/>
        <inertial pos="0 0 0.014" mass="0.11" diaginertia="0.00007 0.00007 0.00009"/>
        <geom name="stove_knob2_dial" type="cylinder" pos="0 0 0.009" size="0.018 0.009"
              rgba="0.82 0.84 0.88 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="stove_knob2_fin" type="box" pos="0 0 0.029" size="0.021 0.0065 0.013"
              friction="2.6 0.06 0.01" condim="4" rgba="0.22 0.56 0.88 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== ARTICULATED COUNTERTOP MICROWAVE (BACK-RIGHT) =================== -->
    <body name="microwave" pos="{mwx:.4} {mwy:.4} 0.0">
      <geom name="mw_back" type="box" pos="0.095 0 0.092" size="0.008 0.125 0.092"
            rgba="0.20 0.22 0.25 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_top" type="box" pos="0 0 0.180" size="0.102 0.125 0.008"
            rgba="0.22 0.24 0.28 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_bot" type="box" pos="0 0 0.008" size="0.102 0.125 0.008"
            rgba="0.22 0.24 0.28 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_left" type="box" pos="0 0.118 0.092" size="0.102 0.008 0.092"
            rgba="0.22 0.24 0.28 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_right" type="box" pos="0 -0.118 0.092" size="0.102 0.008 0.092"
            rgba="0.22 0.24 0.28 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_cavity_light" type="box" pos="0.075 0.02 0.092" size="0.004 0.075 0.065"
            rgba="0.95 0.85 0.55 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="mw_turntable_glass" type="cylinder" pos="0.008 0.020 0.022" size="0.062 0.004"
            rgba="0.72 0.88 0.94 0.42" contype="1" conaffinity="1" group="1"/>
      <geom name="mw_panel" type="box" pos="-0.098 -0.088 0.092" size="0.006 0.032 0.082"
            rgba="0.12 0.13 0.16 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="mw_display_led" type="box" pos="-0.104 -0.088 0.138" size="0.002 0.022 0.012"
            rgba="0.18 0.92 0.48 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="mw_btn_row1" type="box" pos="-0.104 -0.088 0.106" size="0.002 0.020 0.007"
            rgba="0.28 0.30 0.34 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="mw_btn_row2" type="box" pos="-0.104 -0.088 0.082" size="0.002 0.020 0.007"
            rgba="0.28 0.30 0.34 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="mw_btn_start" type="box" pos="-0.104 -0.088 0.052" size="0.002 0.020 0.009"
            rgba="0.24 0.68 0.44 1.0" contype="0" conaffinity="0" group="2"/>
      <body name="microwave_door" pos="-0.098 0.112 0.0">
        <joint name="microwave_door_joint" type="hinge" axis="0 0 -1" range="0.0 1.65"
               damping="0.6" frictionloss="0.12" armature="0.01"/>
        <inertial pos="0 -0.08 0.092" mass="0.26" diaginertia="0.0009 0.0009 0.0012"/>
        <geom name="mw_door_col" type="box" pos="0 -0.080 0.092" size="0.007 0.082 0.082"
              rgba="0.26 0.29 0.33 1.0" contype="1" conaffinity="1" group="3"/>
        <!-- 4-rail stainless door frame + tinted Fresnel glass viewing window -->
        <geom name="mw_door_rail_top" type="box" pos="0 -0.080 0.163" size="0.007 0.082 0.011"
              rgba="0.26 0.29 0.33 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="mw_door_rail_bot" type="box" pos="0 -0.080 0.021" size="0.007 0.082 0.011"
              rgba="0.26 0.29 0.33 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="mw_door_rail_l" type="box" pos="0 -0.010 0.092" size="0.007 0.012 0.062"
              rgba="0.26 0.29 0.33 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="mw_door_rail_r" type="box" pos="0 -0.150 0.092" size="0.007 0.012 0.062"
              rgba="0.26 0.29 0.33 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="mw_door_glass" type="box" pos="-0.002 -0.080 0.092" size="0.002 0.060 0.060"
              rgba="0.14 0.19 0.24 0.42" contype="0" conaffinity="0" group="2"/>
        <geom name="mw_door_handle" type="box" pos="-0.024 -0.148 0.092" size="0.008 0.008 0.044"
              friction="2.6 0.06 0.01" condim="4" rgba="0.82 0.85 0.88 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== SLIDING WOODEN TEA DRAWER + MATCHA BLOCK (LEFT) =================== -->
    <body name="drawer_cabinet" pos="{dx:.4} {dy:.4} 0.0" quat="{dqw:.5} 0 0 {dqz:.5}">
      <geom name="cab_back" type="box" pos="0 0.070 0.048" size="0.078 0.006 0.048"
            rgba="0.44 0.29 0.18 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_left" type="box" pos="-0.074 0.006 0.048" size="0.006 0.064 0.048"
            rgba="0.44 0.29 0.18 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_right" type="box" pos="0.074 0.006 0.048" size="0.006 0.064 0.048"
            rgba="0.44 0.29 0.18 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_top" type="box" pos="0 0.010 0.094" size="0.080 0.064 0.005"
            rgba="0.40 0.26 0.16 1.0" contype="1" conaffinity="1" group="1"/>

      <body name="drawer_box" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0 0.155"
               damping="3.5" frictionloss="1.8" armature="0.02"/>
        <inertial pos="0 -0.01 0.032" mass="0.42" diaginertia="0.0012 0.0012 0.0018"/>
        <geom name="drawer_bottom" type="box" pos="0 0.002 0.006" size="0.062 0.056 0.004"
              rgba="0.68 0.52 0.36 1.0" friction="0.5 0.02 0.01" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_front" type="box" pos="0 -0.056 0.044" size="0.066 0.005 0.042"
              rgba="0.60 0.42 0.26 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_back" type="box" pos="0 0.056 0.030" size="0.062 0.004 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_left" type="box" pos="-0.061 0.0 0.030" size="0.004 0.056 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_right" type="box" pos="0.061 0.0 0.030" size="0.004 0.056 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle_post_l" type="box" pos="-0.022 -0.074 0.056" size="0.004 0.016 0.005"
              rgba="0.86 0.68 0.24 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle_post_r" type="box" pos="0.022 -0.074 0.056" size="0.004 0.016 0.005"
              rgba="0.86 0.68 0.24 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle" type="box" pos="0 -0.092 0.056" size="0.028 0.009 0.010"
              friction="2.6 0.08 0.01" condim="4" rgba="0.90 0.72 0.26 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <body name="matcha_block" pos="{gx:.4} {gy:.4} 0.032">
      <freejoint name="matcha_block_free"/>
      <inertial pos="0 0 0" mass="0.14" diaginertia="0.00006 0.00006 0.00006"/>
      <geom name="matcha_block_geom" type="box" size="0.018 0.018 0.018"
            friction="0.65 0.04 0.01" condim="4" rgba="0.18 0.74 0.28 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- =================== HINGED SPICE CABINET (LEFT-MID) =================== -->
    <body name="spice_cabinet" pos="{cabx:.4} {caby:.4} 0.0">
      <geom name="scab_back" type="box" pos="0 0.068 0.068" size="0.072 0.006 0.068"
            rgba="0.26 0.33 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_left" type="box" pos="-0.068 0.004 0.068" size="0.006 0.064 0.068"
            rgba="0.26 0.33 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_right" type="box" pos="0.068 0.004 0.068" size="0.006 0.064 0.068"
            rgba="0.26 0.33 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_top" type="box" pos="0 0.004 0.132" size="0.072 0.068 0.006"
            rgba="0.24 0.30 0.35 1.0" contype="1" conaffinity="1" group="1"/>
      <body name="spice_door" pos="-0.064 -0.062 0.0">
        <joint name="cabinet_hinge" type="hinge" axis="0 0 -1" range="0.0 1.75"
               damping="0.6" frictionloss="0.15" armature="0.01"/>
        <inertial pos="0.064 0 0.066" mass="0.26" diaginertia="0.0008 0.0008 0.0010"/>
        <geom name="spice_door_leaf" type="box" pos="0.064 0 0.066" size="0.062 0.006 0.060"
              rgba="0.32 0.41 0.48 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="spice_door_handle" type="box" pos="0.106 -0.022 0.066" size="0.008 0.016 0.024"
              friction="2.4 0.06 0.01" condim="4" rgba="0.90 0.72 0.26 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== GLASS-FRONT ARTICULATED MINI-FRIDGE (FAR BACK-LEFT) =================== -->
    <body name="kitchen_fridge" pos="{frx:.4} {fry:.4} 0.0">
      <geom name="fridge_back" type="box" pos="0.088 0 0.150" size="0.008 0.095 0.150"
            rgba="0.82 0.85 0.89 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="fridge_top" type="box" pos="0 0 0.295" size="0.095 0.095 0.008"
            rgba="0.80 0.83 0.87 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="fridge_bot" type="box" pos="0 0 0.008" size="0.095 0.095 0.008"
            rgba="0.80 0.83 0.87 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="fridge_side_l" type="box" pos="0 0.088 0.150" size="0.095 0.008 0.150"
            rgba="0.78 0.81 0.85 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="fridge_side_r" type="box" pos="0 -0.088 0.150" size="0.095 0.008 0.150"
            rgba="0.78 0.81 0.85 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="fridge_interior_light" type="box" pos="0.074 0 0.268" size="0.005 0.068 0.012"
            rgba="0.86 0.96 1.00 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="fridge_shelf_glass" type="box" pos="0.005 0 0.145" size="0.075 0.080 0.004"
            rgba="0.78 0.92 0.98 0.36" contype="1" conaffinity="1" group="1"/>
      <body name="fridge_door" pos="-0.092 0.086 0.0">
        <!-- axis="0 0 -1" swings the glass door smoothly OUTWARD toward the robots! -->
        <joint name="fridge_door_joint" type="hinge" axis="0 0 -1" range="0.0 1.75"
               damping="0.7" frictionloss="0.14" armature="0.01"/>
        <inertial pos="0 -0.086 0.150" mass="0.34" diaginertia="0.0014 0.0014 0.0016"/>
        <geom name="fridge_door_col" type="box" pos="0 -0.086 0.150" size="0.008 0.088 0.142"
              rgba="0.82 0.85 0.89 1.0" contype="1" conaffinity="1" group="3"/>
        <!-- 4-rail stainless steel glass-door frame + clear Fresnel glass window -->
        <geom name="fridge_door_rail_top" type="box" pos="0 -0.086 0.281" size="0.008 0.088 0.012"
              rgba="0.82 0.85 0.89 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="fridge_door_rail_bot" type="box" pos="0 -0.086 0.019" size="0.008 0.088 0.012"
              rgba="0.82 0.85 0.89 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="fridge_door_rail_l" type="box" pos="0 -0.010 0.150" size="0.008 0.012 0.122"
              rgba="0.82 0.85 0.89 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="fridge_door_rail_r" type="box" pos="0 -0.162 0.150" size="0.008 0.012 0.122"
              rgba="0.82 0.85 0.89 1.0" contype="0" conaffinity="0" group="2"/>
        <geom name="fridge_door_glass" type="box" pos="-0.001 -0.086 0.150" size="0.002 0.064 0.119"
              rgba="0.76 0.90 0.97 0.24" contype="0" conaffinity="0" group="2"/>
        <geom name="fridge_door_handle" type="box" pos="-0.022 -0.156 0.160" size="0.008 0.008 0.056"
              friction="2.6 0.06 0.01" condim="4" rgba="0.88 0.72 0.28 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== WALNUT KNIFE BLOCK WITH CHEF KNIVES =================== -->
    <body name="knife_block" pos="{kbx:.4} {kby:.4} 0.0">
      <geom name="knife_block_wood" type="box" pos="0 0 0.068" quat="0.98481 0 0.17365 0" size="0.042 0.032 0.072"
            rgba="0.44 0.27 0.15 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="knife_handle_1" type="box" pos="-0.024 -0.014 0.156" quat="0.98481 0 0.17365 0" size="0.008 0.006 0.028"
            rgba="0.16 0.17 0.19 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="knife_handle_2" type="box" pos="-0.024 0.000 0.162" quat="0.98481 0 0.17365 0" size="0.008 0.006 0.032"
            rgba="0.16 0.17 0.19 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="knife_handle_3" type="box" pos="-0.024 0.014 0.152" quat="0.98481 0 0.17365 0" size="0.007 0.005 0.024"
            rgba="0.16 0.17 0.19 1.0" contype="0" conaffinity="0" group="2"/>
    </body>

    <!-- =================== STAINLESS SINK & SCULPTED GOOSENECK FAUCET =================== -->
    <geom name="sink_rim" type="box" pos="{snkx:.4} {snky:.4} 0.004" size="0.115 0.150 0.004"
          rgba="0.80 0.83 0.86 1" contype="0" conaffinity="0" group="2"/>
    <geom name="sink_basin_dark" type="box" pos="{snkx:.4} {snky:.4} 0.006" size="0.094 0.126 0.003"
          rgba="0.26 0.30 0.35 1" contype="0" conaffinity="0" group="2"/>
    <geom name="sink_drain" type="cylinder" pos="{snkx:.4} {snky:.4} 0.0085" size="0.018 0.001"
          rgba="0.65 0.68 0.72 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_goose_vis" type="mesh" mesh="faucet_goose" pos="{snkx:.4} {snky:.4} 0.0"
          rgba="0.86 0.88 0.91 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_base_esc" type="cylinder" pos="{fstemx:.4} {snky:.4} 0.008" size="0.020 0.008"
          rgba="0.84 0.86 0.89 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_hot_lever" type="cylinder" pos="{fstemx:.4} {fhoty:.4} 0.018" size="0.010 0.018"
          rgba="0.86 0.30 0.24 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_cold_lever" type="cylinder" pos="{fstemx:.4} {fcoldy:.4} 0.018" size="0.010 0.018"
          rgba="0.24 0.56 0.88 1" contype="0" conaffinity="0" group="2"/>
    <!-- Working Rotary Faucet Valve Handle (twist to turn running sink water ON/OFF!) -->
    <body name="faucet_valve_base" pos="{fvalx:.4} {fvaly:.4} 0.0">
      <geom name="faucet_valve_post" type="cylinder" pos="0 0 0.016" size="0.016 0.016"
            rgba="0.82 0.85 0.88 1" contype="1" conaffinity="1" group="1"/>
      <body name="faucet_valve" pos="0 0 0.032">
        <joint name="faucet_valve_joint" type="hinge" axis="0 0 1" range="0.0 1.60"
               damping="0.4" frictionloss="0.06" armature="0.006"/>
        <inertial pos="0 0 0.010" mass="0.08" diaginertia="0.00004 0.00004 0.00005"/>
        <geom name="faucet_valve_lever" type="box" pos="0 0 0.014" size="0.022 0.006 0.012"
              friction="2.5 0.06 0.01" condim="4" rgba="0.22 0.62 0.92 1.0"
              contype="1" conaffinity="1" group="1"/>
      </body>
    </body>"#,
        sx = cfg.stove_xy[0],
        sy = cfg.stove_xy[1],
        b1x = b1_lx,
        b1y = b1_ly,
        b2x = b2_lx,
        b2y = b2_ly,
        k1x = cfg.knob1_xy[0],
        k1y = cfg.knob1_xy[1],
        k2x = cfg.knob2_xy[0],
        k2y = cfg.knob2_xy[1],
        mwx = cfg.microwave_xy[0],
        mwy = cfg.microwave_xy[1],
        dx = cfg.drawer_xy[0],
        dy = cfg.drawer_xy[1],
        dqw = dqw,
        dqz = dqz,
        gx = gem_wx,
        gy = gem_wy,
        cabx = cfg.cabinet_xy[0],
        caby = cfg.cabinet_xy[1],
        frx = cfg.fridge_xy[0],
        fry = cfg.fridge_xy[1],
        kbx = cfg.knife_block_xy[0],
        kby = cfg.knife_block_xy[1],
        snkx = cfg.sink_xy[0],
        snky = cfg.sink_xy[1],
        fstemx = cfg.sink_xy[0] + 0.095,
        fhoty = cfg.sink_xy[1] - 0.048,
        fcoldy = cfg.sink_xy[1] + 0.048,
        fvalx = cfg.sink_xy[0] - 0.125,
        fvaly = cfg.sink_xy[1] + 0.075,
    )
}

pub fn appliance_contacts_xml() -> &'static str {
    r#"    <exclude body1="stove_knob_base" body2="stove_knob"/>
    <exclude body1="stove_knob2_base" body2="stove_knob2"/>
    <exclude body1="drawer_cabinet" body2="drawer_box"/>
    <exclude body1="spice_cabinet" body2="spice_door"/>
    <exclude body1="microwave" body2="microwave_door"/>
    <exclude body1="kitchen_fridge" body2="fridge_door"/>
    <exclude body1="faucet_valve_base" body2="faucet_valve"/>"#
}
